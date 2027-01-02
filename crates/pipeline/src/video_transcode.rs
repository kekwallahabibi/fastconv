//! Native video + audio transcoding across all supported containers.
//!
//! Source packets are demuxed once into the canonical representation, each
//! track is either copied or decoded/re-encoded by a pure-Rust codec backend,
//! then the tracks are interleaved and muxed through a crash-safe staging
//! file. NVENC modes are routed to the GPU backend with no silent CPU fallback.

use std::borrow::{Borrow, Cow};
use std::fs;
#[cfg(test)]
#[allow(
    unused_imports,
    reason = "file helpers are used only by feature-gated tests"
)]
use std::fs::{File, OpenOptions};
use std::io::{self, Cursor, Write};
use std::num::{NonZeroU8, NonZeroU32, NonZeroU64, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use fc_flac::bitsink::ByteSink;
use fc_flac::component::{BitRepr, StreamInfo as FlacStreamInfo};
use fc_flac::error::Verify;
use fc_flac::source::{Fill, FrameBuf};

use fastconv_domain::video::VideoDecodePaths;
use fastconv_domain::{
    AnimationMeta, AudioBitrate, AudioChannels, AudioEncodeConfig, AudioSampleRate,
    AudioTrackAction, DomainError, ExternalAudioTrack, GpuBackend, HardwareBackend, SpeedFactor,
    TargetAudioCodec, VideoCodec, VideoContainerFormat, VideoDecodeMode, VideoEncodeMode,
    VideoTrackAction, VideoTranscodeItem, VideoTranscodePlan, VideoTranscodeReport,
    aac_frame_capacity_bps,
};
use fc_audio_demux::{
    AudioBuffer as DemuxAudioBuffer, FlacDecoder, VorbisDecoder, make_audio_decoder,
    open_with_extension,
};
use fc_opus::{Application, MAX_PACKET_BYTES, OpusEncoder};
use fc_resample::audioadapter_buffers::owned::InterleavedOwned;
use fc_resample::{Fft, FixedSync, Indexing, Resampler};

use crate::PipelineError;
use crate::filter_hook::{
    AudioPcmFilter, NoopAudioPcmFilter, NoopSpatialFilter, NoopTemporalFilter, RationalFps,
    SpatialFilter, TemporalEmission, TrimRange, VideoTemporalFilter, Yuv420Destination,
    Yuv420Source, estimate_source_rational_fps,
};
use crate::observer::{ExecutionContext, ExecutionObserver, ProgressReporter, ThrottledProgress};
use crate::staging::StagingTarget;
use crate::video_anim::{self, AnimFrameInfo};
use crate::video_bitstream::{
    PcmFormat, default_opus_head, extract_flac_streaminfo_from_mkv_codec_private,
    pack_xiph_laced_vorbis_headers, parse_flac_streaminfo, unpack_xiph_laced_vorbis_headers,
    vorbis_ident_info, wrap_adts,
};
#[cfg(test)]
use crate::video_codecs::decode_video_track_streaming;
#[cfg(test)]
#[allow(
    unused_imports,
    reason = "CPU encoder is used only by feature-gated tests"
)]
use crate::video_codecs::encode_video_cpu;
use crate::video_codecs::{
    CpuVideoStreamEncoder, DecodedFrameInfo, EncodedVideoStream, STREAMING_VIDEO_MEMORY_CAP_BYTES,
    Yuv420FrameRef, decode_video_track_streaming_with_cancel, decode_video_track_yuv420_streaming,
    nv12_buffer_len,
};
#[cfg(test)]
#[allow(
    unused_imports,
    reason = "video helpers are used only by feature-gated tests"
)]
use crate::video_codecs::{Yuv420Frame, clone_yuv420_frame, decode_video_track};
use crate::video_container::{
    ContainerMedia, ContainerPacket, ContainerTrack, TrackPresentation, US_TIMESCALE, demux_video,
    mux_video, rescale_ticks, visible_track_starts,
};

const AAC_BITRATE_BPS: u32 = 128_000;
const MP3_BITRATE_KBPS: u32 = 192;
const MP3_LOW_RATE_BITRATE_KBPS: u32 = 128;
const OPUS_BITRATE: i32 = 128_000;
const OPUS_RATE: u32 = 48_000;
const OPUS_FRAME: usize = 960;
const AAC_FRAME: usize = 1024;
const MP3_RATES: [u32; 9] = [
    8_000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000,
];
/// CPU video encoding is memory hungry (especially AV1/VP9), so at most two
/// files are transcoded in parallel regardless of the requested worker count.
/// Non-streaming paths (animation, PCM and full-clip helpers) still retain
/// decoded bytes per track, so cap them explicitly instead of exhausting RAM.
/// The CPU video transcode path streams through a bounded recycled frame pool
/// and is charged against `STREAMING_VIDEO_MEMORY_CAP_BYTES` instead.
const MAX_DECODED_BYTES_PER_TRACK: u64 = 1_073_741_824;
/// ~32 KB per stereo `f32` chunk: the decoded PCM working set stays bounded
/// regardless of the source duration.
const AUDIO_PCM_CHUNK_FRAMES: usize = 4_096;
/// PTS differences below this are microsecond round-off, not a real hole in a
/// PCM track's presentation timeline.
const PCM_PTS_GAP_TOLERANCE_US: u64 = 1_000;
/// `MAX_PCM_BYTES_PER_FILE / size_of::<f32>()` for filtered audio scratch.
const AUDIO_FILTER_MAX_SAMPLES: usize = 128 * 1024 * 1024;
const AUDIO_PACKET_BATCH_SIZE: usize = 32;
const AUDIO_QUEUE_CAPACITY: usize = 16;
/// Cap on a single decoded Vorbis frame.
/// A hostile packet can never make us resize beyond this bound.
const VORBIS_FRAME_SAMPLE_CAP: usize = 8_192 * 32;
/// Number of PCM frames fed to `fc-vorbis` per `encode_audio_block` call.
const VORBIS_CHUNK_FRAMES: usize = 4_096;
/// Upper bound on a Vorbis `CodecPrivate` blob held in memory.
const VORBIS_CONFIG_CAP: usize = 1_048_576;
/// Cap on a single decoded FLAC frame (65 535 samples, up to 8 channels).
const FLAC_FRAME_SAMPLE_CAP: usize = 65_535 * 8;
const MP3_FRAME_SAMPLE_CAP: usize = 1_048_576;
/// Number of FLAC/PCM frames encoded per block before flushing a packet.
const FLAC_CHUNK_FRAMES: usize = 4_096;
const PCM_CHUNK_FRAMES: usize = 1_024;
/// Indeterminate intra-file progress spacing when the frame/packet total is
/// unknown (temporal retiming, presentation edits): one update per 16 units so
/// a long encode stays live without flooding the observer.
const VIDEO_UNKNOWN_STRIDE: u64 = 16;

/// Absolute presentation time of one codec frame, computed from its exact
/// rational sample position so a long stream never accumulates rounding drift.
fn sample_pts_us(sample_offset: u64, sample_rate: u32) -> i64 {
    rescale_ticks(
        i64::try_from(sample_offset).unwrap_or(i64::MAX),
        1,
        sample_rate,
    )
}

/// Final decode-order sort for collected packets. The duration tie-break
/// keeps zero-duration metadata packets (the MP3 Info/LAME tag, released
/// last at encoder finish but stamped at the first packet's DTS) ahead of
/// the audio packet sharing that DTS: decoders must see the tag before
/// any audio so gapless trimming initializes from the stream start.
fn sort_packets_decode_order(packets: &mut [ContainerPacket]) {
    packets.sort_by_key(|packet| (packet.dts, packet.track, packet.duration));
}

/// File-relative timestamp of decoded sample `index` on the trim selector's
/// floor-rounded grid. The edit filter uses the same floor computation, so the
/// lead-in helper and the selector agree on where a sample lands.
fn audio_trim_sample_pts(index: u64, rate: u32, origin_us: i64) -> i64 {
    let offset = u128::from(index)
        .saturating_mul(1_000_000)
        .checked_div(u128::from(rate))
        .unwrap_or(0);
    i64::try_from(offset)
        .unwrap_or(i64::MAX)
        .saturating_add(origin_us)
}

fn decode_error(path: &Path, reason: impl Into<String>) -> PipelineError {
    PipelineError::DecodeFailed {
        path: path.to_path_buf(),
        reason: reason.into(),
    }
}

fn encode_error(path: &Path, reason: impl Into<String>) -> PipelineError {
    PipelineError::EncodeFailed {
        path: path.to_path_buf(),
        reason: reason.into(),
    }
}

/// Typed view of a borrowed-or-owned packet; the return type disambiguates
/// `Borrow` from the blanket `Borrow<P> for P` implementation.
fn borrowed_packet<P: Borrow<ContainerPacket>>(packet: &P) -> &ContainerPacket {
    packet.borrow()
}

fn decode_order<P>(packets: &[P]) -> Vec<&ContainerPacket>
where
    P: Borrow<ContainerPacket>,
{
    let mut ordered: Vec<&ContainerPacket> = packets.iter().map(borrowed_packet).collect();
    ordered.sort_by_key(|packet| (packet.dts, packet.pts));
    ordered
}

/// Linear resampling of interleaved `f32` PCM. Retained as the reference
/// whole-track implementation for the codec unit tests; production transcodes
/// use [`StreamingResampler`].
#[cfg(test)]
fn resample_interleaved(
    samples: &[f32],
    channels: usize,
    from_rate: u32,
    to_rate: u32,
) -> Result<Vec<f32>, PipelineError> {
    if from_rate == to_rate {
        return Ok(samples.to_vec());
    }
    if channels == 0 || from_rate == 0 || to_rate == 0 {
        return Err(encode_error(
            Path::new("resampler"),
            "resampling requires non-zero rates and channels",
        ));
    }
    let mut resampler = Fft::<f32>::new(
        usize::try_from(from_rate).unwrap_or(usize::MAX),
        usize::try_from(to_rate).unwrap_or(usize::MAX),
        1024,
        channels,
        FixedSync::Both,
    )
    .map_err(|err| {
        encode_error(
            Path::new("resampler"),
            format!("failed to create resampler from {from_rate} Hz to {to_rate} Hz: {err}"),
        )
    })?;
    let chunk_in = resampler.input_frames_next();
    let chunk_out = resampler.output_frames_next().max(1);
    let delay = resampler.output_delay();
    let input_frames = samples.len() / channels;
    let expected = usize::try_from(
        u64::try_from(input_frames)
            .unwrap_or(u64::MAX)
            .saturating_mul(u64::from(to_rate))
            / u64::from(from_rate),
    )
    .unwrap_or(usize::MAX);
    // A chunk always produces `chunk_out` frames. Feed zero chunks after the
    // input ends until `expected` valid frames remain once the startup delay is
    // dropped; a short clip (even an empty one) still needs those zero chunks.
    let needed = expected.saturating_add(delay);
    let max_calls = input_frames
        .div_ceil(chunk_in.max(1))
        .saturating_add(needed.div_ceil(chunk_out))
        .saturating_add(4);
    let mut raw = Vec::new();
    let mut in_storage = vec![0.0_f32; chunk_in.saturating_mul(channels)];
    let mut out_storage = vec![0.0_f32; chunk_out.saturating_mul(channels)];
    let mut consumed = 0_usize;
    let mut produced = 0_usize;
    for _ in 0..max_calls {
        if produced >= needed {
            break;
        }
        let take = chunk_in.min(input_frames.saturating_sub(consumed));
        in_storage.fill(0.0);
        if take > 0 {
            let start = consumed.saturating_mul(channels);
            let end = start.saturating_add(take.saturating_mul(channels));
            if let Some(source) = samples.get(start..end) {
                in_storage[..source.len()].copy_from_slice(source);
            }
        }
        let input = InterleavedOwned::new_from(std::mem::take(&mut in_storage), channels, chunk_in)
            .map_err(|err| {
                encode_error(
                    Path::new("resampler"),
                    format!("invalid resampler input: {err}"),
                )
            })?;
        let mut output =
            InterleavedOwned::new_from(std::mem::take(&mut out_storage), channels, chunk_out)
                .map_err(|err| {
                    encode_error(
                        Path::new("resampler"),
                        format!("invalid resampler output: {err}"),
                    )
                })?;
        let indexing = Indexing::new().partial_len(take);
        let (_, written) = resampler
            .process_into_buffer(&input, &mut output, Some(&indexing))
            .map_err(|err| {
                encode_error(Path::new("resampler"), format!("resampling failed: {err}"))
            })?;
        in_storage = input.take_data();
        out_storage = output.take_data();
        let usable = written.saturating_mul(channels).min(out_storage.len());
        raw.extend_from_slice(&out_storage[..usable]);
        consumed = consumed.saturating_add(take);
        produced = produced.saturating_add(written);
    }
    let start = delay.saturating_mul(channels);
    let end = start.saturating_add(expected.saturating_mul(channels));
    Ok(raw.get(start..end).unwrap_or(&[]).to_vec())
}

/// Incremental resampler. Only a rate change instantiates the FFT engine;
/// otherwise chunks pass straight through. Full input blocks are processed as
/// they arrive and the final partial block plus the FFT overlap tail are
/// flushed in `finish`, capped to the exact `in * to / from` frame count.
struct StreamingResampler {
    resampler: Option<Fft<f32>>,
    channels: usize,
    from_rate: u32,
    to_rate: u32,
    /// Interleaved samples not yet forming a complete input chunk.
    staging: Vec<f32>,
    chunk_in: usize,
    chunk_out: usize,
    /// Startup delay still to drop from the very front of the output stream.
    skip_remaining: usize,
    in_storage: Vec<f32>,
    out_storage: Vec<f32>,
    total_in_frames: u64,
    emitted_out_frames: u64,
    /// Hard cap on the output accumulated by one `push`, in samples: the
    /// scratch budget left after the engine and staging buffers are admitted.
    /// `push` reserves exactly its predicted output and rejects anything above
    /// this, so the transient output never pushes the stream past the budget.
    max_output_samples: usize,
    /// Target (post-remix) channel count the caller configured; sizes the
    /// same-rate remix block charge. The rate-change path charges the
    /// 8-channel domain cap instead, independent of the actual layout.
    target_channels: usize,
}

impl StreamingResampler {
    /// Same-rate construction: no engine, but the passthrough copy and the
    /// channel-remix block allocated from it coexist. Charge each once: the
    /// copy allowance is `max_output_samples` itself, so subtract only the
    /// remix block (one production slice at the configured target layout)
    /// from the budget, and require the remainder to hold at least one
    /// production slice so construction never admits a budget that every
    /// nonempty push would then reject.
    fn new_passthrough(
        channels: usize,
        target_channels: usize,
        from_rate: u32,
        to_rate: u32,
        max_scratch_bytes: usize,
    ) -> Result<Self, PipelineError> {
        let f32_bytes = std::mem::size_of::<f32>();
        let remix_samples = AUDIO_PCM_CHUNK_FRAMES.saturating_mul(target_channels);
        let slice_samples = AUDIO_PCM_CHUNK_FRAMES.saturating_mul(channels);
        let needed_bytes = remix_samples
            .saturating_add(slice_samples)
            .saturating_mul(f32_bytes);
        if needed_bytes > max_scratch_bytes {
            return Err(encode_error(
                Path::new("resampler"),
                format!(
                    "resampler working set of {needed_bytes} bytes exceeds the {max_scratch_bytes}-byte budget"
                ),
            ));
        }
        Ok(Self {
            resampler: None,
            channels,
            from_rate,
            to_rate,
            staging: Vec::new(),
            chunk_in: 0,
            chunk_out: 0,
            skip_remaining: 0,
            in_storage: Vec::new(),
            out_storage: Vec::new(),
            total_in_frames: 0,
            emitted_out_frames: 0,
            max_output_samples: (max_scratch_bytes / f32_bytes).saturating_sub(remix_samples),
            target_channels,
        })
    }

    /// Caller-facing budget minimum (same-rate): the budget must hold one
    /// production slice (`AUDIO_PCM_CHUNK_FRAMES` frames at the source
    /// channel count) plus one remix block (one slice at the target channel
    /// count); smaller budgets are rejected here at construction rather
    /// than on the first push.
    fn new(
        channels: usize,
        target_channels: usize,
        from_rate: u32,
        to_rate: u32,
        max_scratch_bytes: usize,
    ) -> Result<Self, PipelineError> {
        if channels == 0 || target_channels == 0 || from_rate == 0 || to_rate == 0 {
            return Err(encode_error(
                Path::new("resampler"),
                "resampling requires non-zero rates and channels",
            ));
        }
        if from_rate == to_rate {
            return Self::new_passthrough(
                channels,
                target_channels,
                from_rate,
                to_rate,
                max_scratch_bytes,
            );
        }
        let from = usize::try_from(from_rate).unwrap_or(usize::MAX);
        let to = usize::try_from(to_rate).unwrap_or(usize::MAX);
        // Reject a configuration that cannot fit the budget before the engine
        // allocates its tables, plans and work buffers.
        let engine_peak = Fft::<f32>::peak_bytes(from, to, 1024, channels).map_err(|err| {
            encode_error(
                Path::new("resampler"),
                format!("failed to size resampler from {from_rate} Hz to {to_rate} Hz: {err}"),
            )
        })?;
        if engine_peak > max_scratch_bytes {
            return Err(encode_error(
                Path::new("resampler"),
                format!(
                    "resampler needs {engine_peak} bytes, exceeding the {max_scratch_bytes}-byte budget"
                ),
            ));
        }
        let resampler =
            Fft::<f32>::new(from, to, 1024, channels, FixedSync::Both).map_err(|err| {
                encode_error(
                    Path::new("resampler"),
                    format!(
                        "failed to create resampler from {from_rate} Hz to {to_rate} Hz: {err}"
                    ),
                )
            })?;
        let chunk_in = resampler.input_frames_next();
        let chunk_out = resampler.output_frames_next().max(1);
        let delay = resampler.output_delay();
        let in_len = chunk_in.saturating_mul(channels);
        let out_len = chunk_out.saturating_mul(channels);
        let max_output_samples =
            Self::admit(engine_peak, in_len, out_len, chunk_out, max_scratch_bytes)?;
        let mut in_storage = Vec::new();
        in_storage.try_reserve_exact(in_len).map_err(|_| {
            encode_error(
                Path::new("resampler"),
                format!("cannot allocate {in_len} resampler input samples"),
            )
        })?;
        in_storage.resize(in_len, 0.0_f32);
        let mut out_storage = Vec::new();
        out_storage.try_reserve_exact(out_len).map_err(|_| {
            encode_error(
                Path::new("resampler"),
                format!("cannot allocate {out_len} resampler output samples"),
            )
        })?;
        out_storage.resize(out_len, 0.0_f32);
        Ok(Self {
            resampler: Some(resampler),
            channels,
            from_rate,
            to_rate,
            staging: Vec::new(),
            chunk_in,
            chunk_out,
            skip_remaining: delay,
            in_storage,
            out_storage,
            total_in_frames: 0,
            emitted_out_frames: 0,
            max_output_samples,
            target_channels,
        })
    }

    /// Checks the coexisting engine, staging and transient buffers against the
    /// scratch budget and returns the sample allowance left for output.
    fn admit(
        engine_peak: usize,
        in_len: usize,
        out_len: usize,
        chunk_out: usize,
        max_scratch_bytes: usize,
    ) -> Result<usize, PipelineError> {
        let f32_bytes = std::mem::size_of::<f32>();
        // One staged input block plus the per-block output copy.
        let caller_peak = in_len
            .saturating_add(out_len)
            .saturating_add(in_len)
            .saturating_add(out_len)
            .saturating_mul(f32_bytes);
        // One output block (the drain block, reserved with
        // `try_reserve_exact` at one output hop and capacity-checked in
        // `finish`, or the passthrough copy) plus one remix output block
        // (target channels capped at 8 in the domain) coexist with the
        // above.
        let transient = chunk_out
            .max(AUDIO_PCM_CHUNK_FRAMES)
            .saturating_mul(8)
            .saturating_mul(2)
            .saturating_mul(f32_bytes);
        let total = engine_peak
            .saturating_add(caller_peak)
            .saturating_add(transient);
        if total > max_scratch_bytes {
            return Err(encode_error(
                Path::new("resampler"),
                format!(
                    "resampler working set of {total} bytes exceeds the {max_scratch_bytes}-byte budget"
                ),
            ));
        }
        Ok(max_scratch_bytes.saturating_sub(total) / f32_bytes)
    }

    /// Peak bytes of engine state plus staging/work buffers. Admission is
    /// enforced in [`Self::new`] and [`Self::push`]; the caller also reads
    /// this exact peak to size the budget it hands to coexisting filter
    /// state, so the shared cap covers both owners. This figure must match
    /// the footprint `new` admitted per branch — a larger report would
    /// shrink the downstream allowance below what admission reserved for
    /// the coexisting owner.
    fn working_set_bytes(&self) -> usize {
        let f32_bytes = std::mem::size_of::<f32>();
        // staging is bounded by one input block; the per-block output copy by
        // one output block. Charge capacity plus those peaks.
        self.resampler
            .as_ref()
            .map_or(0, Fft::working_set_bytes)
            .saturating_add(
                self.staging
                    .capacity()
                    .max(self.chunk_in.saturating_mul(self.channels))
                    .saturating_mul(f32_bytes),
            )
            .saturating_add(self.in_storage.capacity().saturating_mul(f32_bytes))
            .saturating_add(
                self.out_storage
                    .capacity()
                    .saturating_mul(2)
                    .saturating_mul(f32_bytes),
            )
            // One output block plus one channel-remix output block (target
            // channels capped at 8 in the domain). The same-rate branch
            // admits exactly one production slice at the source channel
            // count plus one remix block, so report that same footprint.
            .saturating_add(if self.resampler.is_none() {
                AUDIO_PCM_CHUNK_FRAMES
                    .saturating_mul(self.channels)
                    .saturating_add(AUDIO_PCM_CHUNK_FRAMES.saturating_mul(self.target_channels))
                    .saturating_mul(f32_bytes)
            } else {
                self.chunk_out
                    .max(AUDIO_PCM_CHUNK_FRAMES)
                    .saturating_mul(8)
                    .saturating_mul(2)
                    .saturating_mul(f32_bytes)
            })
    }

    /// Appends full output frames to `out`, dropping the leading startup delay
    /// and never exceeding `budget` total emitted frames.
    fn emit(
        &mut self,
        out: &mut Vec<f32>,
        raw: &[f32],
        budget: u64,
        limit: usize,
    ) -> Result<(), PipelineError> {
        let channels = self.channels.max(1);
        for frame in raw.chunks(channels) {
            if self.skip_remaining > 0 {
                self.skip_remaining -= 1;
                continue;
            }
            if self.emitted_out_frames >= budget {
                break;
            }
            if out.len().saturating_add(frame.len()) > limit {
                return Err(encode_error(
                    Path::new("resampler"),
                    "resampled audio chunk exceeds the scratch budget",
                ));
            }
            out.try_reserve(frame.len()).map_err(|_| {
                encode_error(
                    Path::new("resampler"),
                    "cannot allocate resampler output buffer",
                )
            })?;
            out.extend_from_slice(frame);
            self.emitted_out_frames = self.emitted_out_frames.saturating_add(1);
        }
        Ok(())
    }

    /// Processes one zero-padded input chunk with `valid_frames` real frames at
    /// the front and appends its output, trimmed to the frame budget.
    fn process_block(
        &mut self,
        valid_frames: usize,
        budget: u64,
        out: &mut Vec<f32>,
        limit: usize,
    ) -> Result<(), PipelineError> {
        let input = InterleavedOwned::new_from(
            std::mem::take(&mut self.in_storage),
            self.channels,
            self.chunk_in,
        )
        .map_err(|err| {
            encode_error(
                Path::new("resampler"),
                format!("invalid resampler input: {err}"),
            )
        })?;
        let mut output = InterleavedOwned::new_from(
            std::mem::take(&mut self.out_storage),
            self.channels,
            self.chunk_out,
        )
        .map_err(|err| {
            encode_error(
                Path::new("resampler"),
                format!("invalid resampler output: {err}"),
            )
        })?;
        let indexing = Indexing::new().partial_len(valid_frames);
        let (_, written) = self
            .resampler
            .as_mut()
            .ok_or_else(|| encode_error(Path::new("resampler"), "resampler is not configured"))?
            .process_into_buffer(&input, &mut output, Some(&indexing))
            .map_err(|err| {
                encode_error(Path::new("resampler"), format!("resampling failed: {err}"))
            })?;
        self.in_storage = input.take_data();
        self.out_storage = output.take_data();
        let usable = written
            .saturating_mul(self.channels)
            .min(self.out_storage.len());
        let mut raw = Vec::new();
        raw.try_reserve_exact(usable).map_err(|_| {
            encode_error(
                Path::new("resampler"),
                "cannot allocate resampler output copy",
            )
        })?;
        raw.extend_from_slice(&self.out_storage[..usable]);
        self.emit(out, &raw, budget, limit)?;
        Ok(())
    }

    fn push(&mut self, samples: &[f32]) -> Result<Vec<f32>, PipelineError> {
        self.total_in_frames = self.total_in_frames.saturating_add(
            u64::try_from(samples.len() / self.channels.max(1)).unwrap_or(u64::MAX),
        );
        if self.resampler.is_none() {
            if samples.len() > self.max_output_samples {
                return Err(encode_error(
                    Path::new("resampler"),
                    "resampled audio chunk exceeds the remaining scratch budget",
                ));
            }
            let mut out = Vec::new();
            out.try_reserve_exact(samples.len()).map_err(|_| {
                encode_error(
                    Path::new("resampler"),
                    "cannot allocate resampler output buffer",
                )
            })?;
            out.extend_from_slice(samples);
            return Ok(out);
        }
        if self.chunk_in == 0 {
            return Err(encode_error(
                Path::new("resampler"),
                "resampler requires a non-zero input block size",
            ));
        }
        let block_samples = self.chunk_in.saturating_mul(self.channels);
        self.staging
            .try_reserve_exact(block_samples.saturating_sub(self.staging.len()))
            .map_err(|_| {
                encode_error(
                    Path::new("resampler"),
                    "cannot allocate resampler staging buffer",
                )
            })?;
        let mut out = Vec::new();
        let frames_in = samples.len() / self.channels.max(1);
        // Worst-case output for this input, so the output buffer's capacity is
        // exact (no amortised doubling) and charged against the budget left
        // after the engine and staging buffers.
        // One extra block covers a partial block left in staging, and each
        // block can emit at most `chunk_out` frames.
        let predicted = frames_in
            .div_ceil(self.chunk_in.max(1))
            .saturating_add(1)
            .saturating_mul(self.chunk_out)
            .saturating_add(2)
            .saturating_mul(self.channels);
        if predicted > self.max_output_samples {
            return Err(encode_error(
                Path::new("resampler"),
                "resampled audio chunk exceeds the remaining scratch budget",
            ));
        }
        out.try_reserve_exact(predicted).map_err(|_| {
            encode_error(
                Path::new("resampler"),
                "cannot allocate resampler output buffer",
            )
        })?;
        let mut rest = samples;
        while !rest.is_empty() {
            let need = block_samples.saturating_sub(self.staging.len());
            let take = need.min(rest.len());
            self.staging.extend_from_slice(&rest[..take]);
            rest = &rest[take..];
            if self.staging.len() == block_samples {
                let copied = block_samples.min(self.in_storage.len());
                self.in_storage[..copied].copy_from_slice(&self.staging[..copied]);
                self.process_block(self.chunk_in, u64::MAX, &mut out, predicted)?;
                self.staging.clear();
            }
        }
        Ok(out)
    }

    /// Drains the padded final chunk plus the FFT overlap tail, handing each
    /// output block to `emit` as soon as it is produced.
    ///
    /// The tail is never accumulated into one buffer: the delayed audio plus
    /// a partial final hop can exceed any per-push allowance in aggregate
    /// even though every block fits on its own, so aggregating would discard
    /// the conversion at end of stream after every push was admitted. Each
    /// block is capped at one output hop (`chunk_out` frames), which the
    /// admission charge already covers alongside the staging buffers.
    /// Emission stays capped at the exact whole-track frame count.
    fn finish(
        &mut self,
        emit: &mut dyn FnMut(&[f32]) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError> {
        if self.resampler.is_none() {
            return Ok(());
        }
        // Cap the whole tail (padded final chunk + zero drain) at the exact
        // whole-track frame count so the timeline never stretches.
        let expected = self.total_in_frames.saturating_mul(u64::from(self.to_rate))
            / u64::from(self.from_rate.max(1));
        let budget = expected;
        let chunk_out_u64 = u64::try_from(self.chunk_out.max(1)).unwrap_or(u64::MAX);
        // The engine's own tail bound says how much zero input it may still
        // need; converting that to output-sized iterations keeps the drain
        // sufficient for the sinc fallback as well as the WOLA path.
        let tail_input = self.resampler.as_ref().map_or(0, Fft::tail_input_frames);
        let tail_calls = tail_input.div_ceil(self.chunk_in.max(1));
        let max_flush = usize::try_from(budget.div_ceil(chunk_out_u64))
            .unwrap_or(usize::MAX)
            .saturating_add(tail_calls)
            .saturating_add(8);
        // One bounded block at a time, handed downstream before the next
        // block is produced. The block is reserved for one output hop with
        // `try_reserve_exact` and its reported capacity is checked against
        // that bound, so the capacity live alongside the (likewise
        // capacity-checked) remix output stays within the admitted
        // transient allowance by construction, not by assumption about
        // reservation reporting.
        let block_limit = self.chunk_out.saturating_mul(self.channels);
        let mut block = Vec::new();
        block.try_reserve_exact(block_limit).map_err(|_| {
            encode_error(
                Path::new("resampler"),
                "cannot allocate resampler drain buffer",
            )
        })?;
        if block.capacity() != block_limit {
            return Err(encode_error(
                Path::new("resampler"),
                "resampler drain buffer capacity exceeds the admitted block bound",
            ));
        }
        let staged_frames = self.staging.len() / self.channels.max(1);
        if staged_frames > 0 {
            self.in_storage.fill(0.0);
            let copied = staged_frames
                .saturating_mul(self.channels)
                .min(self.in_storage.len())
                .min(self.staging.len());
            self.in_storage[..copied].copy_from_slice(&self.staging[..copied]);
            block.clear();
            self.process_block(staged_frames, budget, &mut block, block_limit)?;
            self.staging.clear();
            if !block.is_empty() {
                emit(&block)?;
            }
        }
        for _ in 0..max_flush {
            if self.emitted_out_frames >= budget {
                break;
            }
            self.in_storage.fill(0.0);
            block.clear();
            self.process_block(0, budget, &mut block, block_limit)?;
            if !block.is_empty() {
                emit(&block)?;
            }
        }
        if self.emitted_out_frames < budget {
            return Err(encode_error(
                Path::new("resampler"),
                format!(
                    "resampler drained {} frames, expected {budget}",
                    self.emitted_out_frames
                ),
            ));
        }
        Ok(())
    }
}

/// Converts interleaved container PCM bytes to bounded interleaved `f32`.
/// The caller validates that `data` is a whole number of frames.
// One arm per exact representation keeps endianness and depth explicit.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn pcm_bytes_to_f32(data: &[u8], format: PcmFormat) -> Vec<f32> {
    let bytes = usize::from(format.bytes_per_sample());
    let mut out = Vec::with_capacity(data.len() / bytes.max(1));
    for sample in data.chunks_exact(bytes.max(1)) {
        let value = match format {
            PcmFormat::U8 => (f32::from(sample[0]) - 128.0_f32) / 128.0_f32,
            PcmFormat::S16Le | PcmFormat::S16Be => {
                let raw = if format == PcmFormat::S16Le {
                    i16::from_le_bytes([sample[0], sample[1]])
                } else {
                    i16::from_be_bytes([sample[0], sample[1]])
                };
                f32::from(raw) / 32_768.0_f32
            }
            PcmFormat::S24Le => {
                let raw = (i32::from(sample[2]) << 24
                    | i32::from(sample[1]) << 16
                    | i32::from(sample[0]) << 8)
                    >> 8;
                raw as f32 / 8_388_608.0_f32
            }
            PcmFormat::S24Be => {
                let raw = (i32::from(sample[0]) << 24
                    | i32::from(sample[1]) << 16
                    | i32::from(sample[2]) << 8)
                    >> 8;
                raw as f32 / 8_388_608.0_f32
            }
            PcmFormat::S32Le => {
                let raw = i32::from_le_bytes([sample[0], sample[1], sample[2], sample[3]]);
                raw as f32 / 2_147_483_648.0_f32
            }
            PcmFormat::S32Be => {
                let raw = i32::from_be_bytes([sample[0], sample[1], sample[2], sample[3]]);
                raw as f32 / 2_147_483_648.0_f32
            }
            PcmFormat::F32Le => f32::from_le_bytes([sample[0], sample[1], sample[2], sample[3]]),
            PcmFormat::F32Be => f32::from_be_bytes([sample[0], sample[1], sample[2], sample[3]]),
            PcmFormat::F64Le => match <[u8; 8]>::try_from(sample) {
                Ok(bits) => f64::from_le_bytes(bits) as f32,
                Err(_) => continue,
            },
        };
        out.push(value);
    }
    out
}

/// Decodes a track in bounded PCM chunks. `on_chunk` receives interleaved
/// `f32` samples at the decoder's native rate; cancellation is observed on
/// every packet so a failing sibling worker can stop this one immediately.
// One branch per codec keeps decode-order and rate/channel handling explicit.
#[allow(clippy::too_many_lines)]
pub(crate) fn decode_audio_track_chunks<F>(
    path: &Path,
    track: &ContainerTrack,
    packets: &[ContainerPacket],
    cancelled: &AtomicBool,
    mut on_chunk: F,
) -> Result<(), PipelineError>
where
    F: FnMut(&[f32], u32, u16) -> Result<(), PipelineError>,
{
    let ordered = decode_order(packets);
    let channels = track.channels.unwrap_or(2).max(1);
    let mut chunk = Vec::new();
    // `cursor` advances past emitted blocks so a large chunk is not shifted
    // from the front once per output block; the consumed prefix is compacted
    // once per call instead.
    let mut cursor = 0_usize;
    let mut last_rate = 0_u32;
    let mut last_channels = 0_u16;
    let emit_ready = |chunk: &mut Vec<f32>,
                      cursor: &mut usize,
                      rate: u32,
                      decoded: u16,
                      on_chunk: &mut F|
     -> Result<(), PipelineError> {
        let ready = AUDIO_PCM_CHUNK_FRAMES.saturating_mul(usize::from(decoded.max(1)));
        loop {
            let available = chunk.len().saturating_sub(*cursor);
            if available < ready {
                break;
            }
            let end = cursor.saturating_add(ready);
            on_chunk(&chunk[*cursor..end], rate, decoded)?;
            *cursor = end;
        }
        if *cursor > 0 {
            chunk.drain(..*cursor);
            *cursor = 0;
        }
        Ok(())
    };

    match track.codec {
        VideoCodec::Opus => {
            let pre_skip = if track.config.len() >= 12 && &track.config[..8] == b"OpusHead" {
                usize::from(u16::from_le_bytes([track.config[10], track.config[11]]))
            } else {
                0
            };
            let mut decoder = fc_opus::OpusDecoder::new(
                i32::try_from(OPUS_RATE).unwrap_or(i32::MAX),
                usize::from(channels),
            )
            .map_err(|err| decode_error(path, format!("failed to create Opus decoder: {err}")))?;
            if track.config.len() >= 18 && &track.config[..8] == b"OpusHead" {
                decoder.gain_q8 =
                    i32::from(i16::from_le_bytes([track.config[16], track.config[17]]));
            }
            let mut skip = pre_skip;
            let mut block = Vec::new();
            for packet in ordered {
                if cancelled.load(Ordering::Acquire) {
                    return Ok(());
                }
                // Opus packets may hold 2.5-120 ms of audio, not just the
                // 20 ms frame we choose when encoding. Size the output from
                // this packet's TOC instead of over- or under-shadowing it.
                let frames = fc_opus::packet::samples(
                    &packet.data,
                    i32::try_from(OPUS_RATE).unwrap_or(i32::MAX),
                )
                .map_err(|err| {
                    decode_error(path, format!("invalid Opus packet duration: {err}"))
                })?;
                let needed = frames.saturating_mul(usize::from(channels));
                if block.len() < needed {
                    block.resize(needed, 0.0_f32);
                }
                let count = decoder
                    .decode(&packet.data, frames, &mut block[..needed])
                    .map_err(|err| decode_error(path, format!("Opus decode failed: {err}")))?;
                let start = skip.min(count);
                skip = skip.saturating_sub(start);
                if count > start {
                    let from = start.saturating_mul(usize::from(channels));
                    let to = count.saturating_mul(usize::from(channels)).min(needed);
                    if let Some(samples) = block.get(from..to) {
                        chunk.extend_from_slice(samples);
                    }
                }
                emit_ready(&mut chunk, &mut cursor, OPUS_RATE, channels, &mut on_chunk)?;
            }
            last_rate = OPUS_RATE;
            last_channels = channels;
        }
        VideoCodec::Aac => {
            let mut decoder = fc_aac::AacDecoder::new();
            for packet in ordered {
                if cancelled.load(Ordering::Acquire) {
                    return Ok(());
                }
                let adts = wrap_adts(&track.config, &packet.data)
                    .map_err(|reason| decode_error(path, reason))?;
                let frame = decoder
                    .decode(&adts, None)
                    .map_err(|err| decode_error(path, format!("AAC decode failed: {err}")))?;
                last_rate = frame.sample_rate;
                last_channels = frame.channels;
                chunk.extend_from_slice(&frame.samples);
                emit_ready(
                    &mut chunk,
                    &mut cursor,
                    last_rate,
                    last_channels,
                    &mut on_chunk,
                )?;
            }
        }
        VideoCodec::Mp3 => {
            let mut bytes = Vec::new();
            for packet in ordered {
                bytes.extend_from_slice(&packet.data);
            }
            let mut reader = open_with_extension(Cursor::new(bytes), Some("mp3"))
                .map_err(|err| decode_error(path, format!("failed to probe MP3 audio: {err}")))?;
            let audio_track = reader
                .default_audio_track()
                .ok_or_else(|| decode_error(path, "MP3 track has no audio stream"))?
                .clone();
            last_rate = audio_track.params.sample_rate.unwrap_or(0);
            last_channels = audio_track.params.channels.unwrap_or(0);
            let track_id = audio_track.id;
            let mut decoder = make_audio_decoder(&audio_track.params).map_err(|err| {
                decode_error(path, format!("failed to create MP3 decoder: {err}"))
            })?;
            let mut audio_frame = DemuxAudioBuffer::new();
            let mut frame = Vec::new();
            loop {
                if cancelled.load(Ordering::Acquire) {
                    return Ok(());
                }
                let packet = match reader.next_packet() {
                    Ok(Some(packet)) => packet,
                    Ok(None) => break,
                    Err(err) => {
                        return Err(decode_error(path, format!("MP3 packet read failed: {err}")));
                    }
                };
                if packet.track_id != track_id {
                    continue;
                }
                decoder
                    .decode_packet(&packet.data, &mut audio_frame)
                    .map_err(|err| decode_error(path, format!("MP3 decode failed: {err}")))?;
                if (audio_frame.sample_rate != 0
                    && last_rate != 0
                    && audio_frame.sample_rate != last_rate)
                    || (audio_frame.channels != 0
                        && last_channels != 0
                        && audio_frame.channels != last_channels)
                {
                    return Err(decode_error(
                        path,
                        format!(
                            "MP3 decoded format changed mid-stream: {} Hz/{} ch",
                            audio_frame.sample_rate, audio_frame.channels
                        ),
                    ));
                }
                let count = audio_frame.samples_interleaved();
                if count > MP3_FRAME_SAMPLE_CAP {
                    return Err(decode_error(
                        path,
                        format!("MP3 frame of {count} samples exceeds the allocation cap"),
                    ));
                }
                if count > 0 {
                    if frame.len() < count {
                        frame.resize(count, 0.0_f32);
                    }
                    if let Some(slot) = frame.get_mut(..count) {
                        audio_frame.copy_to_f32(slot);
                        chunk.extend_from_slice(&slot[..count]);
                    }
                    emit_ready(
                        &mut chunk,
                        &mut cursor,
                        last_rate,
                        last_channels,
                        &mut on_chunk,
                    )?;
                }
            }
            decoder
                .flush(&mut audio_frame)
                .map_err(|err| decode_error(path, format!("MP3 flush failed: {err}")))?;
            if (audio_frame.sample_rate != 0
                && last_rate != 0
                && audio_frame.sample_rate != last_rate)
                || (audio_frame.channels != 0
                    && last_channels != 0
                    && audio_frame.channels != last_channels)
            {
                return Err(decode_error(
                    path,
                    format!(
                        "MP3 decoded format changed mid-stream: {} Hz/{} ch",
                        audio_frame.sample_rate, audio_frame.channels
                    ),
                ));
            }
            let count = audio_frame.samples_interleaved();
            if count > MP3_FRAME_SAMPLE_CAP {
                return Err(decode_error(
                    path,
                    format!("MP3 frame of {count} samples exceeds the allocation cap"),
                ));
            }
            if count > 0 {
                if frame.len() < count {
                    frame.resize(count, 0.0_f32);
                }
                if let Some(slot) = frame.get_mut(..count) {
                    audio_frame.copy_to_f32(slot);
                    chunk.extend_from_slice(&slot[..count]);
                }
                emit_ready(
                    &mut chunk,
                    &mut cursor,
                    last_rate,
                    last_channels,
                    &mut on_chunk,
                )?;
            }
        }
        VideoCodec::Vorbis => {
            let (ident, _, _) = unpack_xiph_laced_vorbis_headers(&track.config)
                .map_err(|reason| decode_error(path, format!("invalid Vorbis header: {reason}")))?;
            let (ident_channels, ident_rate, _, _) = vorbis_ident_info(ident)
                .map_err(|reason| decode_error(path, format!("invalid Vorbis header: {reason}")))?;
            let mut decoder = VorbisDecoder::from_xiph_headers(&track.config).map_err(|err| {
                decode_error(path, format!("failed to create Vorbis decoder: {err}"))
            })?;
            let mut audio_buf = DemuxAudioBuffer::new();
            let mut frame: Vec<f32> = Vec::new();
            for packet in ordered {
                if cancelled.load(Ordering::Acquire) {
                    return Ok(());
                }
                decoder
                    .decode_packet(&packet.data, &mut audio_buf)
                    .map_err(|err| decode_error(path, format!("Vorbis decode failed: {err}")))?;
                let count = audio_buf.samples_interleaved();
                if count == 0 {
                    // The priming packet produces an empty buffer.
                    continue;
                }
                if count > VORBIS_FRAME_SAMPLE_CAP {
                    return Err(decode_error(
                        path,
                        format!("Vorbis frame of {count} samples exceeds the allocation cap"),
                    ));
                }
                if frame.len() < count {
                    frame.resize(count, 0.0_f32);
                }
                if let Some(slot) = frame.get_mut(..count) {
                    audio_buf.copy_to_f32(slot);
                    chunk.extend_from_slice(&slot[..count]);
                }
                last_rate = ident_rate;
                last_channels = ident_channels;
                emit_ready(
                    &mut chunk,
                    &mut cursor,
                    last_rate,
                    last_channels,
                    &mut on_chunk,
                )?;
            }
        }
        VideoCodec::Flac => {
            // A remuxed track may carry the full `fLaC` metadata chain (e.g. a
            // VORBIS_COMMENT block). Walk it to the validated STREAMINFO body
            // instead of demanding a bare 34-byte config; `track.config` itself
            // stays untouched so a later mux preserves every native block.
            let streaminfo: [u8; 34] = if track.config.starts_with(b"fLaC") {
                extract_flac_streaminfo_from_mkv_codec_private(&track.config).map_err(|reason| {
                    decode_error(path, format!("invalid FLAC metadata: {reason}"))
                })?
            } else {
                track
                    .config
                    .as_slice()
                    .try_into()
                    .map_err(|_| decode_error(path, "FLAC track has no 34-byte STREAMINFO"))?
            };
            let (flac_channels, flac_rate, _) =
                parse_flac_streaminfo(&streaminfo).map_err(|reason| decode_error(path, reason))?;
            let mut decoder = FlacDecoder::new(&streaminfo).map_err(|err| {
                decode_error(path, format!("failed to create FLAC decoder: {err}"))
            })?;
            let mut audio_buf = DemuxAudioBuffer::new();
            let mut frame: Vec<f32> = Vec::new();
            for packet in ordered {
                if cancelled.load(Ordering::Acquire) {
                    return Ok(());
                }
                decoder
                    .decode_packet(&packet.data, &mut audio_buf)
                    .map_err(|err| decode_error(path, format!("FLAC decode failed: {err}")))?;
                let count = audio_buf.samples_interleaved();
                if count > FLAC_FRAME_SAMPLE_CAP {
                    return Err(decode_error(
                        path,
                        format!("FLAC frame of {count} samples exceeds the allocation cap"),
                    ));
                }
                if frame.len() < count {
                    frame.resize(count, 0.0_f32);
                }
                if let Some(slot) = frame.get_mut(..count) {
                    audio_buf.copy_to_f32(slot);
                    chunk.extend_from_slice(&slot[..count]);
                }
                last_rate = flac_rate;
                last_channels = flac_channels;
                emit_ready(
                    &mut chunk,
                    &mut cursor,
                    last_rate,
                    last_channels,
                    &mut on_chunk,
                )?;
            }
        }
        VideoCodec::Pcm => {
            let format = track
                .pcm_format
                .ok_or_else(|| decode_error(path, "PCM track has no sample format"))?;
            let frame_bytes =
                usize::from(format.bytes_per_sample()).saturating_mul(usize::from(channels));
            if frame_bytes == 0 {
                return Err(decode_error(path, "PCM frame size is zero"));
            }
            last_rate = track.sample_rate.unwrap_or(0);
            last_channels = channels;
            // Convert at most one output block of whole frames at a time so a
            // large packet is never duplicated wholesale as f32 and `chunk`
            // stays at one block plus one slice.
            let slice_bytes = AUDIO_PCM_CHUNK_FRAMES
                .max(1)
                .saturating_mul(frame_bytes)
                .max(1);
            for packet in ordered {
                if cancelled.load(Ordering::Acquire) {
                    return Ok(());
                }
                if packet.data.len() % frame_bytes != 0 {
                    return Err(decode_error(
                        path,
                        "PCM packet is not a whole number of frames",
                    ));
                }
                for slice in packet.data.chunks(slice_bytes) {
                    if slice.len() % frame_bytes != 0 {
                        return Err(decode_error(
                            path,
                            "PCM packet is not a whole number of frames",
                        ));
                    }
                    let samples = u64::try_from(slice.len() / frame_bytes)
                        .unwrap_or(u64::MAX)
                        .saturating_mul(u64::from(channels));
                    // `emit_ready` hands off and compacts after every slice, so
                    // budget the live f32 working set, not a cumulative counter
                    // that would eventually reject a long, healthy stream.
                    enforce_live_pcm_budget(path, &chunk, samples)?;
                    chunk.extend_from_slice(&pcm_bytes_to_f32(slice, format));
                    emit_ready(
                        &mut chunk,
                        &mut cursor,
                        last_rate,
                        last_channels,
                        &mut on_chunk,
                    )?;
                }
            }
        }
        other => {
            return Err(decode_error(
                path,
                format!("audio codec {other} is not supported for transcoding"),
            ));
        }
    }

    if chunk.is_empty() {
        return Ok(());
    }
    if last_rate == 0 || last_channels == 0 {
        return Err(decode_error(
            path,
            "audio track has no valid rate or channels",
        ));
    }
    let tail = chunk.clone();
    on_chunk(&tail, last_rate, last_channels)
}

/// Decodes one audio track to interleaved `f32` PCM at its native rate.
#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
#[cfg(test)]
pub(crate) fn decode_audio_track_pcm(
    path: &Path,
    track: &ContainerTrack,
    packets: &[ContainerPacket],
) -> Result<(Vec<f32>, u32, u16), PipelineError> {
    let mut pcm = Vec::new();
    let mut rate = 0_u32;
    let mut channels = 0_u16;
    decode_audio_track_chunks(
        path,
        track,
        packets,
        &AtomicBool::new(false),
        |chunk, sample_rate, decoded_channels| {
            if rate == 0 {
                rate = sample_rate;
                channels = decoded_channels;
            }
            pcm.extend_from_slice(chunk);
            Ok(())
        },
    )?;
    if pcm.is_empty() || rate == 0 || channels == 0 {
        return Err(decode_error(
            path,
            format!("{} track decoded to no audio", track.codec),
        ));
    }
    Ok((pcm, rate, channels))
}

fn aac_config(rate: u32, channels: u16) -> Result<[u8; 2], PipelineError> {
    let index = fc_aac::sf_index_for_rate(rate).ok_or_else(|| {
        encode_error(
            Path::new("aac"),
            format!("sample rate {rate} Hz is not supported by AAC"),
        )
    })?;
    Ok([
        (2_u8 << 3) | (index >> 1),
        ((index & 1) << 7) | u8::try_from(channels << 3).unwrap_or(u8::MAX),
    ])
}

#[cfg(test)]
fn encode_aac_track(
    path: &Path,
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    config: AudioEncodeConfig,
) -> Result<(ContainerTrack, Vec<ContainerPacket>), PipelineError> {
    let rate = configured_audio_rate(TargetAudioCodec::Aac, sample_rate, config);
    let target_channels = configured_audio_channels(channels, config);
    if !(1..=6).contains(&target_channels) || target_channels == 4 {
        return Err(encode_error(
            path,
            format!("AAC output supports 1-3 and 5-6 channels, got {target_channels}"),
        ));
    }
    let resampled = resample_interleaved(samples, usize::from(channels), sample_rate, rate)?;
    let pcm = mix_to_channels(
        &resampled,
        usize::from(channels),
        usize::from(target_channels),
    )?;
    if pcm.is_empty() {
        return Err(encode_error(path, "no samples to encode as AAC"));
    }
    let channels = target_channels;
    let asc = aac_config(rate, channels)?;
    let mut encoder = fc_aac::AacEncoder::new(fc_aac::AacEncoderConfig {
        bitrate_bps: checked_aac_bitrate_bps(config, rate, channels, path)?,
    });
    encoder
        .push_pcm(&pcm, channels, rate)
        .map_err(|err| encode_error(path, format!("AAC encoding failed: {err}")))?;
    encoder.finish();
    let mut raw_frames = Vec::new();
    loop {
        match encoder.next_packet() {
            Ok(packet) => {
                // `fc_aac::AacEncoder` emits raw AAC access units directly.
                if !packet.data.is_empty() {
                    raw_frames.push(packet.data);
                }
            }
            Err(fc_aac::Error::Eof | fc_aac::Error::Again) => break,
            Err(err) => return Err(encode_error(path, format!("AAC drain failed: {err}"))),
        }
    }
    if raw_frames.is_empty() {
        return Err(encode_error(path, "AAC encoder produced no frames"));
    }
    let config = asc.to_vec();
    let frame_samples = u64::try_from(AAC_FRAME).unwrap_or(u64::MAX);
    let mut packets = Vec::with_capacity(raw_frames.len());
    for (index, data) in raw_frames.into_iter().enumerate() {
        let sample_offset = u64::try_from(index)
            .unwrap_or(u64::MAX)
            .saturating_mul(frame_samples);
        let pts = sample_pts_us(sample_offset, rate);
        let next_pts = sample_pts_us(sample_offset.saturating_add(frame_samples), rate);
        let duration = u64::try_from(next_pts.saturating_sub(pts))
            .unwrap_or(1)
            .max(1);
        packets.push(ContainerPacket {
            track: 0,
            pts,
            dts: pts,
            duration,
            keyframe: true,
            data,
        });
    }
    Ok((
        ContainerTrack {
            codec: VideoCodec::Aac,
            width: None,
            height: None,
            channels: Some(channels),
            sample_rate: Some(rate),
            config,
            timescale: US_TIMESCALE,
            presentation_edit: None,
            pcm_format: None,
        },
        packets,
    ))
}

#[cfg(test)]
fn encode_opus_track(
    path: &Path,
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    config: AudioEncodeConfig,
) -> Result<(ContainerTrack, Vec<ContainerPacket>), PipelineError> {
    let target_channels = configured_audio_channels(channels, config);
    if target_channels == 0 || target_channels > 2 {
        return Err(encode_error(
            path,
            format!("Opus output supports mono/stereo only, got {target_channels}"),
        ));
    }
    let rate = configured_audio_rate(TargetAudioCodec::Opus, sample_rate, config);
    let resampled = resample_interleaved(samples, usize::from(channels), sample_rate, rate)?;
    let pcm = mix_to_channels(
        &resampled,
        usize::from(channels),
        usize::from(target_channels),
    )?;
    if pcm.is_empty() {
        return Err(encode_error(path, "no samples to encode as Opus"));
    }
    let channels = target_channels;
    let mut encoder = OpusEncoder::new(
        i32::try_from(rate).unwrap_or(i32::MAX),
        usize::from(channels),
        Application::Audio,
    )
    .map_err(|err| encode_error(path, format!("failed to create Opus encoder: {err}")))?;
    encoder.bitrate_bps = configured_opus_bitrate(config);
    encoder.complexity = 9;
    let head = fc_opus::OpusHead::for_encoder(&encoder, rate);
    let pre_skip = head.pre_skip;
    let frame_samples = OPUS_FRAME.saturating_mul(usize::from(channels));
    let input_frames = pcm.len() / usize::from(channels);
    // The encoder's lookahead is reported as OpusHead pre-skip, so those
    // samples must be fed through the encoder as extra padded frames. Without
    // them playback would end pre-skip samples too early.
    let total_frames = input_frames.saturating_add(usize::from(pre_skip));
    let frames = total_frames.div_ceil(OPUS_FRAME).max(1);
    let final_frames = total_frames
        .saturating_sub(frames.saturating_sub(1).saturating_mul(OPUS_FRAME))
        .clamp(1, OPUS_FRAME);
    let final_duration = u64::try_from(final_frames)
        .unwrap_or(u64::MAX)
        .saturating_mul(1_000_000)
        / u64::from(OPUS_RATE);
    let mut packets = Vec::with_capacity(frames);
    let mut packet = vec![0_u8; MAX_PACKET_BYTES];
    for index in 0..frames {
        let start = index.saturating_mul(frame_samples);
        let mut block = vec![0.0_f32; frame_samples];
        if let Some(source) = pcm.get(start..start.saturating_add(frame_samples).min(pcm.len())) {
            block[..source.len()].copy_from_slice(source);
        }
        let count = encoder
            .encode(&block, OPUS_FRAME, &mut packet)
            .map_err(|err| encode_error(path, format!("Opus encoding failed: {err}")))?;
        if count == 0 {
            return Err(encode_error(path, "Opus encoder produced an empty packet"));
        }
        let pts = i64::try_from(index)
            .unwrap_or(i64::MAX)
            .saturating_mul(20_000);
        packets.push(ContainerPacket {
            track: 0,
            pts,
            dts: pts,
            // Tell the muxer the exact unplayed tail in the last packet: the
            // total decoded duration then equals the source's input duration.
            duration: if index + 1 == frames {
                final_duration
            } else {
                20_000
            },
            keyframe: true,
            data: packet[..count].to_vec(),
        });
    }
    Ok((
        ContainerTrack {
            codec: VideoCodec::Opus,
            width: None,
            height: None,
            channels: Some(channels),
            sample_rate: Some(rate),
            config: default_opus_head(channels, pre_skip),
            timescale: US_TIMESCALE,
            presentation_edit: None,
            pcm_format: None,
        },
        packets,
    ))
}

#[cfg(test)]
fn encode_mp3_track(
    path: &Path,
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    config: AudioEncodeConfig,
) -> Result<(ContainerTrack, Vec<ContainerPacket>), PipelineError> {
    let target_channels = configured_audio_channels(channels, config);
    if target_channels == 0 || target_channels > 2 {
        return Err(encode_error(
            path,
            format!("MP3 output supports mono/stereo only, got {target_channels}"),
        ));
    }
    let rate = configured_audio_rate(TargetAudioCodec::Mp3, sample_rate, config);
    let resampled = resample_interleaved(samples, usize::from(channels), sample_rate, rate)?;
    let pcm = mix_to_channels(
        &resampled,
        usize::from(channels),
        usize::from(target_channels),
    )?;
    if pcm.is_empty() {
        return Err(encode_error(path, "no samples to encode as MP3"));
    }
    let channels = target_channels;
    let mut encoder = fc_mp3::Mp3Encoder::new(fc_mp3::Mp3EncoderConfig {
        bitrate_kbps: checked_mp3_bitrate_kbps(config, rate, path)?,
        vbr_quality: None,
    });
    encoder
        .push_pcm_f32(&pcm, channels, rate)
        .map_err(|err| encode_error(path, format!("MP3 encoding failed: {err}")))?;
    encoder.finish();
    let mut frames = Vec::new();
    loop {
        match encoder.next_packet() {
            Ok(frame) => frames.push(frame),
            Err(fc_mp3::Error::Eof | fc_mp3::Error::Again) => break,
            Err(err) => return Err(encode_error(path, format!("MP3 drain failed: {err}"))),
        }
    }
    if frames.is_empty() {
        return Err(encode_error(path, "MP3 encoder produced no frames"));
    }
    let frame_samples = if rate >= 32_000 { 1_152_u64 } else { 576_u64 };
    let mut packets = Vec::with_capacity(frames.len());
    for (index, data) in frames.into_iter().enumerate() {
        let sample_offset = u64::try_from(index)
            .unwrap_or(u64::MAX)
            .saturating_mul(frame_samples);
        let pts = sample_pts_us(sample_offset, rate);
        let next_pts = sample_pts_us(sample_offset.saturating_add(frame_samples), rate);
        let duration = u64::try_from(next_pts.saturating_sub(pts))
            .unwrap_or(1)
            .max(1);
        packets.push(ContainerPacket {
            track: 0,
            pts,
            dts: pts,
            duration,
            keyframe: true,
            data,
        });
    }
    Ok((
        ContainerTrack {
            codec: VideoCodec::Mp3,
            width: None,
            height: None,
            channels: Some(channels),
            sample_rate: Some(rate),
            config: Vec::new(),
            timescale: US_TIMESCALE,
            presentation_edit: None,
            pcm_format: None,
        },
        packets,
    ))
}

/// Quantizes one `f32` sample to the signed 16-bit range fc-flac expects.
// Rounding/clamping is deliberate: the f32 decoder output is normalized.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn to_s16_i32(sample: f32) -> i32 {
    // Decoding divides signed samples by 32768, so -1.0 must map back to
    // -32768 (not -32767). Multiplying by 32768 keeps the negative endpoint
    // exact; clamping still keeps +1.0 inside i16's asymmetric positive max.
    (sample * 32_768.0).round().clamp(-32_768.0, 32_767.0) as i32
}

/// Interleaved `f32` to signed 16-bit little-endian PCM bytes.
fn pcm_to_s16le(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len().saturating_mul(2));
    for &sample in samples {
        let value = i16::try_from(to_s16_i32(sample)).unwrap_or(0);
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

/// Validated, single-threaded FLAC encoder settings for in-container audio.
fn flac_encoder_config() -> Result<fc_flac::error::Verified<fc_flac::config::Encoder>, PipelineError>
{
    let config = fc_flac::config::Encoder {
        block_size: FLAC_CHUNK_FRAMES,
        multithread: false,
        subframe_coding: fc_flac::config::SubframeCoding { use_lpc: false },
        ..fc_flac::config::Encoder::default()
    };
    config.into_verified().map_err(|(_, err)| {
        encode_error(
            Path::new("flac"),
            format!("invalid FLAC encoder configuration: {err}"),
        )
    })
}

/// Builds the FLAC encoder's `StreamInfo`; `total_samples == 0` means unknown.
fn flac_streaminfo(
    rate: u32,
    channels: u16,
    total_samples: usize,
) -> Result<FlacStreamInfo, PipelineError> {
    let rate = usize::try_from(rate)
        .map_err(|_| encode_error(Path::new("flac"), "FLAC rate exceeds usize"))?;
    let mut info = FlacStreamInfo::new(rate, usize::from(channels), 16).map_err(|err| {
        encode_error(Path::new("flac"), format!("invalid FLAC StreamInfo: {err}"))
    })?;
    // Fixed-block frames must declare equal min/max bounds: when they differ,
    // readers treat frame numbers as absolute sample positions and a second
    // 4096-sample block lands at sample 1 instead of 4096, breaking seeks.
    // The final shorter block is excluded from the min-block-size rule.
    info.set_block_sizes(FLAC_CHUNK_FRAMES, FLAC_CHUNK_FRAMES)
        .map_err(|err| {
            encode_error(
                Path::new("flac"),
                format!("invalid FLAC block sizes: {err}"),
            )
        })?;
    info.set_total_samples(total_samples);
    Ok(info)
}

/// Writes exactly the 34-byte raw FLAC STREAMINFO used as container config.
fn flac_streaminfo_bytes(info: &FlacStreamInfo) -> Result<[u8; 34], PipelineError> {
    let mut sink = ByteSink::new();
    BitRepr::write(info, &mut sink).map_err(|err| {
        encode_error(Path::new("flac"), format!("STREAMINFO write failed: {err}"))
    })?;
    let bytes = sink.into_inner();
    <[u8; 34]>::try_from(bytes).map_err(|bytes| {
        encode_error(
            Path::new("flac"),
            format!("STREAMINFO is {} bytes, expected 34", bytes.len()),
        )
    })
}

/// Minimum FLAC block size accepted by RFC 9639 / `fc-flac`.
const FLAC_MIN_BLOCK_FRAMES: usize = 16;

/// Encodes complete FLAC frames from interleaved `f32` PCM into packets.
///
/// `start_frame_number` is the 0-based FLAC frame index (`0, 1, 2, ...`);
/// `start_sample_offset` is the 0-based sample offset used for timestamps.
/// Returns `(packets, frames_emitted, samples_emitted)`.
fn encode_flac_frames(
    pcm: &[f32],
    channels: u16,
    rate: u32,
    start_frame_number: usize,
    start_sample_offset: u64,
    config: &fc_flac::error::Verified<fc_flac::config::Encoder>,
    info: &FlacStreamInfo,
) -> Result<(Vec<ContainerPacket>, usize, u64), PipelineError> {
    let ch = usize::from(channels);
    if ch == 0 || !pcm.len().is_multiple_of(ch) {
        return Err(encode_error(
            Path::new("flac"),
            "FLAC input is not whole interleaved frames",
        ));
    }
    let mut full_framebuf = FrameBuf::with_size(ch, FLAC_CHUNK_FRAMES).map_err(|err| {
        encode_error(
            Path::new("flac"),
            format!("failed to allocate FLAC frame buffer: {err}"),
        )
    })?;
    let mut packets = Vec::new();
    let mut frame_index = start_frame_number;
    let mut sample_offset = start_sample_offset;
    for block in pcm.chunks(FLAC_CHUNK_FRAMES.saturating_mul(ch)) {
        let frames = block.len() / ch;
        if frames == 0 {
            continue;
        }
        let encoded_frames = frames.max(FLAC_MIN_BLOCK_FRAMES);
        let mut samples = Vec::with_capacity(encoded_frames.saturating_mul(ch));
        samples.extend(block.iter().copied().map(to_s16_i32));
        if encoded_frames > frames {
            samples.resize(encoded_frames.saturating_mul(ch), 0);
        }
        let frame = if encoded_frames == FLAC_CHUNK_FRAMES {
            full_framebuf.fill_interleaved(&samples).map_err(|err| {
                encode_error(Path::new("flac"), format!("FLAC fill failed: {err}"))
            })?;
            fc_flac::encode_fixed_size_frame(config, &full_framebuf, frame_index, info).map_err(
                |err| encode_error(Path::new("flac"), format!("FLAC encoding failed: {err}")),
            )?
        } else {
            let mut tail_buf = FrameBuf::with_size(ch, encoded_frames).map_err(|err| {
                encode_error(
                    Path::new("flac"),
                    format!("failed to allocate final FLAC frame buffer: {err}"),
                )
            })?;
            tail_buf.fill_interleaved(&samples).map_err(|err| {
                encode_error(Path::new("flac"), format!("FLAC fill failed: {err}"))
            })?;
            fc_flac::encode_fixed_size_frame(config, &tail_buf, frame_index, info).map_err(
                |err| encode_error(Path::new("flac"), format!("FLAC encoding failed: {err}")),
            )?
        };
        let mut sink = ByteSink::new();
        BitRepr::write(&frame, &mut sink).map_err(|err| {
            encode_error(Path::new("flac"), format!("FLAC frame write failed: {err}"))
        })?;
        let advance = u64::try_from(frames).unwrap_or(u64::MAX);
        let pts = sample_pts_us(sample_offset, rate);
        let next = sample_pts_us(sample_offset.saturating_add(advance), rate);
        let duration = u64::try_from(next.saturating_sub(pts)).unwrap_or(1).max(1);
        packets.push(ContainerPacket {
            track: 0,
            pts,
            dts: pts,
            duration,
            keyframe: true,
            data: sink.into_inner(),
        });
        frame_index = frame_index.saturating_add(1);
        sample_offset = sample_offset.saturating_add(advance);
    }
    Ok((
        packets,
        frame_index.saturating_sub(start_frame_number),
        sample_offset.saturating_sub(start_sample_offset),
    ))
}

/// Whole-track FLAC encoder retained for codec round-trip tests. Production
/// transcodes use [`StreamingAudioEncoder`] instead.
#[cfg(test)]
fn encode_flac_track(
    path: &Path,
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    config: AudioEncodeConfig,
) -> Result<(ContainerTrack, Vec<ContainerPacket>), PipelineError> {
    let rate = configured_audio_rate(TargetAudioCodec::Flac, sample_rate, config);
    let target_channels = configured_audio_channels(channels, config);
    let resampled = resample_interleaved(samples, usize::from(channels), sample_rate, rate)?;
    let pcm = mix_to_channels(
        &resampled,
        usize::from(channels),
        usize::from(target_channels),
    )?;
    if pcm.is_empty() {
        return Err(encode_error(path, "no samples to encode as FLAC"));
    }
    let total = pcm.len() / usize::from(target_channels.max(1));
    let encoder_config = flac_encoder_config()?;
    let info = flac_streaminfo(rate, target_channels, total)?;
    let streaminfo = flac_streaminfo_bytes(&info)?;
    parse_flac_streaminfo(&streaminfo)
        .map_err(|reason| encode_error(path, format!("invalid FLAC STREAMINFO: {reason}")))?;
    let (mut packets, _, _) =
        encode_flac_frames(&pcm, target_channels, rate, 0, 0, &encoder_config, &info)?;
    for packet in &mut packets {
        packet.track = 0;
    }
    if packets.is_empty() {
        return Err(encode_error(path, "FLAC encoder produced no frames"));
    }
    Ok((
        ContainerTrack {
            codec: VideoCodec::Flac,
            width: None,
            height: None,
            channels: Some(target_channels),
            sample_rate: Some(rate),
            config: streaminfo.to_vec(),
            timescale: US_TIMESCALE,
            presentation_edit: None,
            pcm_format: None,
        },
        packets,
    ))
}

/// Whole-track PCM encoder retained for codec round-trip tests.
#[cfg(test)]
fn encode_pcm_track(
    path: &Path,
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    config: AudioEncodeConfig,
) -> Result<(ContainerTrack, Vec<ContainerPacket>), PipelineError> {
    let rate = configured_audio_rate(TargetAudioCodec::Pcm, sample_rate, config);
    let target_channels = configured_audio_channels(channels, config);
    let resampled = resample_interleaved(samples, usize::from(channels), sample_rate, rate)?;
    let pcm = mix_to_channels(
        &resampled,
        usize::from(channels),
        usize::from(target_channels),
    )?;
    if pcm.is_empty() {
        return Err(encode_error(path, "no samples to encode as PCM"));
    }
    let bytes = pcm_to_s16le(&pcm);
    let frame_bytes = usize::from(target_channels).saturating_mul(2);
    let mut packets = Vec::new();
    for (index, chunk) in bytes
        .chunks(frame_bytes.saturating_mul(PCM_CHUNK_FRAMES))
        .enumerate()
    {
        let first = index.saturating_mul(PCM_CHUNK_FRAMES);
        let frames = chunk.len() / frame_bytes;
        let pts = sample_pts_us(u64::try_from(first).unwrap_or(u64::MAX), rate);
        let next = sample_pts_us(
            u64::try_from(first.saturating_add(frames)).unwrap_or(u64::MAX),
            rate,
        );
        packets.push(ContainerPacket {
            track: 0,
            pts,
            dts: pts,
            duration: u64::try_from(next.saturating_sub(pts)).unwrap_or(1).max(1),
            keyframe: true,
            data: chunk.to_vec(),
        });
    }
    Ok((
        ContainerTrack {
            codec: VideoCodec::Pcm,
            width: None,
            height: None,
            channels: Some(target_channels),
            sample_rate: Some(rate),
            config: Vec::new(),
            timescale: US_TIMESCALE,
            presentation_edit: None,
            pcm_format: Some(PcmFormat::S16Le),
        },
        packets,
    ))
}

/// Whole-track Vorbis encoder retained for codec round-trip tests. Production
/// transcodes use [`StreamingAudioEncoder`] instead.
#[cfg(test)]
fn encode_vorbis_track(
    path: &Path,
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    config: AudioEncodeConfig,
) -> Result<(ContainerTrack, Vec<ContainerPacket>), PipelineError> {
    let target_channels = configured_audio_channels(channels, config);
    let ch = usize::from(target_channels);
    let channel_order = crate::audio::vorbis_plane_sources(ch).ok_or_else(|| {
        encode_error(
            path,
            format!("Vorbis cannot safely map {target_channels} channels"),
        )
    })?;
    let rate = configured_audio_rate(TargetAudioCodec::Vorbis, sample_rate, config);
    let resampled = resample_interleaved(samples, usize::from(channels), sample_rate, rate)?;
    let pcm = mix_to_channels(&resampled, usize::from(channels), ch)?;
    if pcm.is_empty() {
        return Err(encode_error(path, "no samples to encode as Vorbis"));
    }
    let ch_nz = u8::try_from(ch)
        .ok()
        .and_then(NonZeroU8::new)
        .ok_or_else(|| encode_error(path, "Vorbis channel count must be in 1..=255"))?;
    let parts = start_vorbis_encoder(rate, ch_nz.get(), config)?;
    let mut encoder = parts.encoder;
    let mut planes: Vec<Vec<f32>> = vec![Vec::with_capacity(VORBIS_CHUNK_FRAMES); ch];
    let total_frames = pcm.len() / ch;
    for start in (0..total_frames).step_by(VORBIS_CHUNK_FRAMES) {
        let frames = VORBIS_CHUNK_FRAMES.min(total_frames.saturating_sub(start));
        for plane in &mut planes {
            plane.clear();
        }
        for frame_samples in pcm.chunks_exact(ch).skip(start).take(frames) {
            for (plane, &source) in planes.iter_mut().zip(channel_order) {
                if let Some(&value) = frame_samples.get(source) {
                    plane.push(value);
                }
            }
        }
        encoder
            .encode_audio_block(planes.iter())
            .map_err(|err| encode_error(path, format!("Vorbis encoding failed: {err}")))?;
    }
    let finished = encoder
        .finish()
        .map_err(|err| encode_error(path, format!("failed to finalize Vorbis stream: {err}")))?;
    drop(finished);
    let mut timestamps = VorbisTimestamps::new(rate, parts.bs0, parts.bs1);
    let mut packets = Vec::new();
    for packet in drain_ogg_sink(&parts.sink)? {
        packets.push(timestamps.next_packet(packet)?);
    }
    if packets.is_empty() {
        return Err(encode_error(path, "Vorbis encoder produced no packets"));
    }
    Ok((
        ContainerTrack {
            codec: VideoCodec::Vorbis,
            width: None,
            height: None,
            channels: Some(target_channels),
            sample_rate: Some(rate),
            config: parts.private,
            timescale: US_TIMESCALE,
            presentation_edit: None,
            pcm_format: None,
        },
        packets,
    ))
}

/// Encodes decoded PCM into the requested in-container audio codec.
#[cfg(test)]
pub(crate) fn encode_audio_track(
    path: &Path,
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    target: TargetAudioCodec,
    config: AudioEncodeConfig,
) -> Result<(ContainerTrack, Vec<ContainerPacket>), PipelineError> {
    match target {
        TargetAudioCodec::Aac => encode_aac_track(path, samples, sample_rate, channels, config),
        TargetAudioCodec::Opus => encode_opus_track(path, samples, sample_rate, channels, config),
        TargetAudioCodec::Mp3 => encode_mp3_track(path, samples, sample_rate, channels, config),
        TargetAudioCodec::Vorbis => {
            encode_vorbis_track(path, samples, sample_rate, channels, config)
        }
        TargetAudioCodec::Flac => encode_flac_track(path, samples, sample_rate, channels, config),
        TargetAudioCodec::Pcm => encode_pcm_track(path, samples, sample_rate, channels, config),
    }
}

/// Bounded handoff from the audio worker to the muxing thread. A header always
/// precedes that track's packet batches so output track order stays fixed.
enum AudioWorkerEvent {
    TrackHeader {
        new_index: usize,
        track: ContainerTrack,
    },
    PacketBatch(Vec<ContainerPacket>),
}

fn target_audio_rate(target: TargetAudioCodec, source_rate: u32) -> u32 {
    match target {
        TargetAudioCodec::Aac => {
            if fc_aac::sf_index_for_rate(source_rate).is_some() {
                source_rate
            } else {
                OPUS_RATE
            }
        }
        TargetAudioCodec::Opus => OPUS_RATE,
        TargetAudioCodec::Mp3 => {
            if MP3_RATES.contains(&source_rate) {
                source_rate
            } else {
                OPUS_RATE
            }
        }
        TargetAudioCodec::Vorbis => {
            if (8_000..=192_000).contains(&source_rate) {
                source_rate
            } else {
                OPUS_RATE
            }
        }
        TargetAudioCodec::Flac => {
            if (1..=655_350).contains(&source_rate) {
                source_rate
            } else {
                44_100
            }
        }
        TargetAudioCodec::Pcm => {
            if (1..=384_000).contains(&source_rate) {
                source_rate
            } else {
                48_000
            }
        }
    }
}

fn configured_audio_rate(
    target: TargetAudioCodec,
    source_rate: u32,
    config: AudioEncodeConfig,
) -> u32 {
    config.sample_rate().map_or_else(
        || target_audio_rate(target, source_rate),
        AudioSampleRate::hz,
    )
}

fn configured_audio_channels(source_channels: u16, config: AudioEncodeConfig) -> u16 {
    config
        .channels()
        .map_or(source_channels, AudioChannels::count)
}

fn configured_aac_bitrate(config: AudioEncodeConfig, rate: u32, channels: u16) -> u32 {
    config.bitrate().map_or_else(
        || AAC_BITRATE_BPS.min(aac_frame_capacity_bps(rate, channels).max(1)),
        AudioBitrate::bps,
    )
}

/// Resolves and validates the concrete AAC pair before encoder creation. An
/// explicit bitrate can exceed the frame model's per-channel limit even when
/// the default would have been clamped, so the effective pair is checked here.
fn checked_aac_bitrate_bps(
    config: AudioEncodeConfig,
    rate: u32,
    channels: u16,
    path: &Path,
) -> Result<u32, PipelineError> {
    let bps = configured_aac_bitrate(config, rate, channels);
    config
        .validate_effective_aac(bps, rate, channels)
        .map_err(|err| encode_error(path, err.to_string()))?;
    Ok(bps)
}

fn configured_opus_bitrate(config: AudioEncodeConfig) -> i32 {
    config.bitrate().map_or(OPUS_BITRATE, |bitrate| {
        i32::try_from(bitrate.bps()).unwrap_or(OPUS_BITRATE)
    })
}

fn default_mp3_kbps(rate: u32) -> u32 {
    if rate >= 32_000 {
        MP3_BITRATE_KBPS
    } else {
        MP3_LOW_RATE_BITRATE_KBPS
    }
}

fn configured_mp3_kbps(config: AudioEncodeConfig, rate: u32) -> u32 {
    config.bitrate().map_or_else(
        || default_mp3_kbps(rate),
        |bitrate| bitrate.bps().saturating_add(500) / 1_000,
    )
}

/// Resolves and validates the concrete MP3 pair before encoder creation.
/// Either field can come from a worker default rather than an explicit option,
/// so the band check must run on what the encoder actually receives.
fn checked_mp3_bitrate_kbps(
    config: AudioEncodeConfig,
    rate: u32,
    path: &Path,
) -> Result<u32, PipelineError> {
    let kbps = configured_mp3_kbps(config, rate);
    config
        .validate_effective_mp3(kbps.saturating_mul(1_000), rate)
        .map_err(|err| encode_error(path, err.to_string()))?;
    Ok(kbps)
}

/// Interleaved channel remix. `from == to` borrows the input unchanged; any
/// other ratio is expressed per frame with bounded lookups so a truncated PCM
/// chunk can never panic. Mono/stereo are the sources for multichannel AAC
/// upmixes. Every reduction to fewer channels folds the full source average
/// into each retained channel, so center, LFE and surround content survives
/// without exceeding the peak input sample.
fn mix_to_channels(pcm: &[f32], from: usize, to: usize) -> Result<Cow<'_, [f32]>, PipelineError> {
    let invalid = || {
        encode_error(
            Path::new("audio-mix"),
            format!("invalid channel remix from {from} to {to}"),
        )
    };
    if from == 0 || to == 0 {
        return Err(invalid());
    }
    if from == to {
        return Ok(Cow::Borrowed(pcm));
    }
    let frames = pcm.len() / from;
    let out_len = frames.checked_mul(to).ok_or_else(invalid)?;
    let mut out = Vec::new();
    out.try_reserve_exact(out_len).map_err(|_| {
        encode_error(
            Path::new("audio-mix"),
            "cannot allocate channel remix buffer",
        )
    })?;
    let divisor = f32::from(u16::try_from(from).unwrap_or(u16::MAX));
    for frame in pcm.chunks_exact(from) {
        let left = frame.first().copied().unwrap_or(0.0);
        let right = frame.get(1).copied().unwrap_or(left);
        if to == 1 {
            let sum = frame.iter().fold(0.0_f32, |acc, sample| acc + *sample);
            out.push(sum / divisor);
            continue;
        }
        if from > 2 && to == 2 {
            let average = frame.iter().fold(0.0_f32, |sum, sample| sum + *sample) / divisor;
            let left = frame.first().copied().unwrap_or(0.0);
            let right = frame.get(1).copied().unwrap_or(left);
            out.push(f32::midpoint(left, average));
            out.push(f32::midpoint(right, average));
            continue;
        }
        if from > to {
            // Mono and stereo reductions are handled above. For any other
            // target layout, blend the full-source average into every retained
            // channel so discarded channels still reach the output.
            let average = frame.iter().fold(0.0_f32, |sum, sample| sum + *sample) / divisor;
            for channel in 0..to {
                let direct = frame.get(channel).copied().unwrap_or(0.0);
                out.push(f32::midpoint(direct, average));
            }
            continue;
        }
        for channel in 0..to {
            let mixed = match channel {
                0 => left,
                1 => right,
                2 => f32::midpoint(left, right),
                even if even % 2 == 0 => left * 0.5,
                _ => right * 0.5,
            };
            out.push(frame.get(channel).copied().unwrap_or(mixed));
        }
    }
    // The remix output coexists with the drain/passthrough block it was made
    // from, so its reported capacity must stay within the admitted block
    // bound (`out_len`); fail closed if the reservation reports more.
    if out.capacity() > out_len {
        return Err(encode_error(
            Path::new("audio-mix"),
            "channel remix buffer capacity exceeds the admitted block bound",
        ));
    }
    Ok(Cow::Owned(out))
}

// ---- Vorbis: streaming Ogg page -> Matroska packet bridge ------------------

/// One complete Vorbis packet extracted from Ogg pages.
#[derive(Debug)]
struct OggPacket {
    data: Vec<u8>,
    granulepos: i64,
    /// Only the last completed packet on an EOS page carries the end position.
    eos_last: bool,
}

/// Incremental RFC 3533 page parser. It keeps only the bytes of one incomplete
/// page and the bytes of one incomplete packet, never the whole Ogg stream.
#[derive(Default)]
struct OggPacketCollector {
    partial: Vec<u8>,
    continuing: Vec<u8>,
    packets: Vec<OggPacket>,
}

impl OggPacketCollector {
    /// One Ogg page is at most 255 segments of 255 bytes plus its 27-byte
    /// header and segment table (65,307 bytes); 128 KiB gives safe headroom
    /// for a partial page plus the next incoming write.
    const MAX_PARTIAL: usize = 128 * 1024;
    const MAX_PACKET: usize = 1_048_576;

    fn invalid(reason: &'static str) -> io::Error {
        io::Error::new(io::ErrorKind::InvalidData, reason)
    }

    fn drain(&mut self) -> Vec<OggPacket> {
        std::mem::take(&mut self.packets)
    }

    fn push_bytes(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if self.partial.len().saturating_add(bytes.len()) > Self::MAX_PARTIAL {
            return Err(Self::invalid("Ogg page buffer overflow"));
        }
        self.partial.extend_from_slice(bytes);
        self.parse_pages()?;
        Ok(bytes.len())
    }

    fn parse_pages(&mut self) -> io::Result<()> {
        while self.partial.len() >= 27 {
            if &self.partial[..4] != b"OggS" {
                return Err(Self::invalid("invalid Ogg capture pattern"));
            }
            if self.partial[4] != 0 {
                return Err(Self::invalid("unsupported Ogg stream structure version"));
            }
            let nseg = usize::from(self.partial[26]);
            let table_end = 27_usize
                .checked_add(nseg)
                .ok_or_else(|| Self::invalid("Ogg segment table overflow"))?;
            if self.partial.len() < table_end {
                break;
            }
            let mut body_len = 0_usize;
            for &lacing in &self.partial[27..table_end] {
                body_len = usize::from(lacing)
                    .checked_add(body_len)
                    .ok_or_else(|| Self::invalid("Ogg page body overflow"))?;
            }
            let page_len = table_end
                .checked_add(body_len)
                .ok_or_else(|| Self::invalid("Ogg page length overflow"))?;
            if self.partial.len() < page_len {
                break;
            }
            let header_type = self.partial[5];
            let continued = header_type & 0x01 != 0;
            if continued && self.continuing.is_empty() {
                return Err(Self::invalid("unexpected Ogg continuation page"));
            }
            if !continued && !self.continuing.is_empty() {
                return Err(Self::invalid(
                    "incomplete Ogg packet before non-continuation page",
                ));
            }
            let granule_bytes: [u8; 8] = self.partial[6..14]
                .try_into()
                .map_err(|_| Self::invalid("truncated Ogg granule position"))?;
            let granulepos = i64::from_le_bytes(granule_bytes);
            let completed = self.partial[27..table_end]
                .iter()
                .filter(|&&lacing| lacing < 255)
                .count();
            let eos = header_type & 0x04 != 0;
            let mut offset = table_end;
            let mut seen = 0_usize;
            for &lacing in &self.partial[27..table_end] {
                let end = offset
                    .checked_add(usize::from(lacing))
                    .ok_or_else(|| Self::invalid("Ogg segment overflow"))?;
                let segment = self
                    .partial
                    .get(offset..end)
                    .ok_or_else(|| Self::invalid("truncated Ogg segment"))?;
                if self.continuing.len().saturating_add(segment.len()) > Self::MAX_PACKET {
                    return Err(Self::invalid("Ogg packet exceeds the allocation cap"));
                }
                self.continuing.extend_from_slice(segment);
                offset = end;
                // A lacing value below 255 terminates this packet. A value of
                // exactly 255 continues it, possibly onto the next page.
                if lacing < 255 {
                    seen = seen.saturating_add(1);
                    self.packets.push(OggPacket {
                        data: std::mem::take(&mut self.continuing),
                        granulepos,
                        eos_last: eos && seen == completed,
                    });
                }
            }
            self.partial.drain(..page_len);
        }
        Ok(())
    }
}

/// `io::Write` sink handed to `fc-vorbis`; parses pages as they are written.
struct OggPacketSink(Arc<Mutex<OggPacketCollector>>);

impl Write for OggPacketSink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut collector = self
            .0
            .lock()
            .map_err(|_| io::Error::other("Ogg collector lock poisoned"))?;
        collector.push_bytes(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn drain_ogg_sink(sink: &Arc<Mutex<OggPacketCollector>>) -> Result<Vec<OggPacket>, PipelineError> {
    let mut collector = sink
        .lock()
        .map_err(|_| encode_error(Path::new("vorbis"), "Ogg collector lock poisoned"))?;
    Ok(collector.drain())
}

/// State produced once the Vorbis headers and encoder are ready.
struct VorbisEncoderParts {
    encoder: fc_vorbis::Encoder<OggPacketSink>,
    sink: Arc<Mutex<OggPacketCollector>>,
    private: Vec<u8>,
    bs0: u64,
    bs1: u64,
}

/// Builds an `fc-vorbis` encoder over a bounded Ogg sink and extracts the
/// three Xiph-laced header packets into a Matroska `CodecPrivate` blob.
fn start_vorbis_encoder(
    rate: u32,
    channels: u8,
    config: AudioEncodeConfig,
) -> Result<VorbisEncoderParts, PipelineError> {
    let rate_nz = NonZeroU32::new(rate)
        .ok_or_else(|| encode_error(Path::new("vorbis"), "Vorbis rate must be non-zero"))?;
    let ch_nz = NonZeroU8::new(channels)
        .ok_or_else(|| encode_error(Path::new("vorbis"), "Vorbis channels must be non-zero"))?;
    let strategy = match config.bitrate() {
        None => fc_vorbis::BitrateManagementStrategy::QualityVbr {
            target_quality: 0.4,
        },
        Some(bitrate) => {
            let average = NonZeroU32::new(bitrate.bps()).ok_or_else(|| {
                encode_error(
                    Path::new("vorbis"),
                    "Vorbis average bitrate must be non-zero",
                )
            })?;
            fc_vorbis::BitrateManagementStrategy::Abr {
                average_bitrate: average,
            }
        }
    };
    let sink = Arc::new(Mutex::new(OggPacketCollector::default()));
    let encoder = fc_vorbis::EncoderBuilder::new(rate_nz, ch_nz, OggPacketSink(Arc::clone(&sink)))
        .bitrate_management_strategy(strategy)
        .build()
        .map_err(|err| {
            encode_error(
                Path::new("vorbis"),
                format!("failed to create Vorbis encoder: {err}"),
            )
        })?;
    let headers = drain_ogg_sink(&sink)?;
    if headers.len() < 3 {
        return Err(encode_error(
            Path::new("vorbis"),
            format!(
                "Vorbis encoder emitted {} header packets, expected 3",
                headers.len()
            ),
        ));
    }
    let private =
        pack_xiph_laced_vorbis_headers(&headers[0].data, &headers[1].data, &headers[2].data)
            .map_err(|reason| {
                encode_error(
                    Path::new("vorbis"),
                    format!("invalid Vorbis header: {reason}"),
                )
            })?;
    if private.len() > VORBIS_CONFIG_CAP {
        return Err(encode_error(
            Path::new("vorbis"),
            "Vorbis CodecPrivate exceeds the allocation cap",
        ));
    }
    let (ident_channels, ident_rate, bs0, bs1) = vorbis_ident_info(&headers[0].data)
        .map_err(|reason| encode_error(Path::new("vorbis"), reason))?;
    if ident_channels != u16::from(channels) || ident_rate != rate {
        return Err(encode_error(
            Path::new("vorbis"),
            format!(
                "Vorbis ident header disagrees with the encoder: {ident_channels}ch/{ident_rate} Hz vs {channels}ch/{rate} Hz"
            ),
        ));
    }
    Ok(VorbisEncoderParts {
        encoder,
        sink,
        private,
        bs0,
        bs1,
    })
}

/// Converts extracted Ogg packets into microsecond-timestamped Matroska
/// packets. `bs0`/`bs1` are Vorbis blocksize exponents (Vorbis I §4.2.2), so
/// the sample advance of a block pair is `(2^prev + 2^cur) / 4`.
struct VorbisTimestamps {
    rate: u32,
    bs0: u64,
    bs1: u64,
    sample_offset: u64,
    prev_bs: Option<u64>,
    last_pts: i64,
}

impl VorbisTimestamps {
    fn new(rate: u32, bs0: u64, bs1: u64) -> Self {
        Self {
            rate,
            bs0,
            bs1,
            sample_offset: 0,
            prev_bs: None,
            last_pts: 0,
        }
    }

    fn next_packet(&mut self, packet: OggPacket) -> Result<ContainerPacket, PipelineError> {
        let path = Path::new("vorbis");
        if packet.data.is_empty() || packet.data[0] & 1 != 0 {
            return Err(encode_error(path, "invalid Vorbis audio packet header"));
        }
        let cur_bs = if self.bs0 == self.bs1 || (packet.data[0] & 0x02) == 0 {
            self.bs0
        } else {
            self.bs1
        };
        let (pts, duration) = match self.prev_bs {
            None => {
                // The first audio block is the priming packet; it plays no
                // samples and sits at time zero.
                (0_i64, 1_u64)
            }
            Some(prev) => {
                let prev_size = 1_u64
                    .checked_shl(u32::try_from(prev).unwrap_or(32))
                    .unwrap_or(u64::MAX);
                let cur_size = 1_u64
                    .checked_shl(u32::try_from(cur_bs).unwrap_or(32))
                    .unwrap_or(u64::MAX);
                let raw_samples = prev_size.saturating_add(cur_size) / 4;
                let effective = if packet.eos_last && packet.granulepos >= 0 {
                    let granule = u64::try_from(packet.granulepos).unwrap_or(u64::MAX);
                    granule.saturating_sub(self.sample_offset).min(raw_samples)
                } else {
                    raw_samples
                };
                let pts = sample_pts_us(self.sample_offset, self.rate);
                let next_pts =
                    sample_pts_us(self.sample_offset.saturating_add(effective), self.rate);
                let duration = u64::try_from(next_pts.saturating_sub(pts))
                    .unwrap_or(1)
                    .max(1);
                self.sample_offset = self.sample_offset.saturating_add(effective);
                (pts, duration)
            }
        };
        if pts < self.last_pts {
            return Err(encode_error(
                path,
                format!(
                    "Vorbis timestamps went backwards ({pts} < {})",
                    self.last_pts
                ),
            ));
        }
        self.last_pts = pts;
        self.prev_bs = Some(cur_bs);
        Ok(ContainerPacket {
            track: 0,
            pts,
            dts: pts,
            duration,
            keyframe: true,
            data: packet.data,
        })
    }
}

/// Incremental encoder for the four in-container audio codecs. It is created
/// on the first decoded chunk, so its rate and channel count come from real
/// PCM rather than guessed container metadata.
enum StreamingAudioEncoder {
    Aac {
        rate: u32,
        channels: u16,
        encoder: fc_aac::AacEncoder,
        sample_offset: u64,
    },
    Opus {
        channels: u16,
        encoder: Box<OpusEncoder>,
        pre_skip: u16,
        frame_samples: usize,
        leftover: Vec<f32>,
        held: Option<ContainerPacket>,
        frames_emitted: usize,
        input_frames: usize,
    },
    Mp3 {
        rate: u32,
        channels: u16,
        encoder: Box<fc_mp3::Mp3Encoder>,
        sample_offset: u64,
        frame_samples: u64,
        // The first packet is the LAME Info tag; its counts are only final
        // after `finish()`, so hold it back until the tag is completed.
        held_tag: Option<ContainerPacket>,
    },
    Vorbis {
        channels: u8,
        encoder: Option<Box<fc_vorbis::Encoder<OggPacketSink>>>,
        sink: Arc<Mutex<OggPacketCollector>>,
        planes: Vec<Vec<f32>>,
        channel_order: &'static [usize],
        timestamps: VorbisTimestamps,
    },
    Flac {
        channels: u16,
        rate: u32,
        config: fc_flac::error::Verified<fc_flac::config::Encoder>,
        info: FlacStreamInfo,
        frame_number: usize,
        sample_offset: u64,
        pending: Vec<f32>,
    },
    Pcm {
        channels: u16,
        rate: u32,
        sample_offset: u64,
        pending: Vec<u8>,
    },
}

impl StreamingAudioEncoder {
    // One branch per target codec keeps validation and header construction explicit.
    #[allow(clippy::too_many_lines)]
    fn start(
        target: TargetAudioCodec,
        channels: u16,
        rate: u32,
        config: AudioEncodeConfig,
    ) -> Result<(Self, ContainerTrack), PipelineError> {
        match target {
            TargetAudioCodec::Aac => {
                if !(1..=6).contains(&channels) || channels == 4 {
                    return Err(encode_error(
                        Path::new("aac"),
                        format!("AAC output supports 1-3 and 5-6 channels, got {channels}"),
                    ));
                }
                let asc = aac_config(rate, channels)?.to_vec();
                let mut encoder = fc_aac::AacEncoder::new(fc_aac::AacEncoderConfig {
                    bitrate_bps: checked_aac_bitrate_bps(config, rate, channels, Path::new("aac"))?,
                });
                // Without this the encoder buffers the whole track and emits no
                // packet until `finish()`, defeating the bounded audio queue.
                // Must be set before the first `push_pcm`.
                encoder.set_streaming(true);
                let track = ContainerTrack {
                    codec: VideoCodec::Aac,
                    width: None,
                    height: None,
                    channels: Some(channels),
                    sample_rate: Some(rate),
                    config: asc,
                    timescale: US_TIMESCALE,
                    presentation_edit: None,
                    pcm_format: None,
                };
                Ok((
                    Self::Aac {
                        rate,
                        channels,
                        encoder,
                        sample_offset: 0,
                    },
                    track,
                ))
            }
            TargetAudioCodec::Opus => {
                if channels == 0 || channels > 2 {
                    return Err(encode_error(
                        Path::new("opus"),
                        format!("Opus output supports mono/stereo only, got {channels}"),
                    ));
                }
                let mut opus_encoder = OpusEncoder::new(
                    i32::try_from(OPUS_RATE).unwrap_or(i32::MAX),
                    usize::from(channels),
                    Application::Audio,
                )
                .map_err(|err| {
                    encode_error(
                        Path::new("opus"),
                        format!("failed to create Opus encoder: {err}"),
                    )
                })?;
                opus_encoder.bitrate_bps = configured_opus_bitrate(config);
                opus_encoder.complexity = 9;
                let head = fc_opus::OpusHead::for_encoder(&opus_encoder, OPUS_RATE);
                let pre_skip = head.pre_skip;
                let track = ContainerTrack {
                    codec: VideoCodec::Opus,
                    width: None,
                    height: None,
                    channels: Some(channels),
                    sample_rate: Some(OPUS_RATE),
                    config: default_opus_head(channels, pre_skip),
                    timescale: US_TIMESCALE,
                    presentation_edit: None,
                    pcm_format: None,
                };
                Ok((
                    Self::Opus {
                        channels,
                        encoder: Box::new(opus_encoder),
                        pre_skip,
                        frame_samples: OPUS_FRAME.saturating_mul(usize::from(channels)),
                        leftover: Vec::new(),
                        held: None,
                        frames_emitted: 0,
                        input_frames: 0,
                    },
                    track,
                ))
            }
            TargetAudioCodec::Mp3 => {
                if channels == 0 || channels > 2 {
                    return Err(encode_error(
                        Path::new("mp3"),
                        format!("MP3 output supports mono/stereo only, got {channels}"),
                    ));
                }
                let mp3_encoder = Box::new(fc_mp3::Mp3Encoder::new(fc_mp3::Mp3EncoderConfig {
                    bitrate_kbps: checked_mp3_bitrate_kbps(config, rate, Path::new("mp3"))?,
                    vbr_quality: None,
                }));
                let track = ContainerTrack {
                    codec: VideoCodec::Mp3,
                    width: None,
                    height: None,
                    channels: Some(channels),
                    sample_rate: Some(rate),
                    config: Vec::new(),
                    timescale: US_TIMESCALE,
                    presentation_edit: None,
                    pcm_format: None,
                };
                Ok((
                    Self::Mp3 {
                        rate,
                        channels,
                        encoder: mp3_encoder,
                        sample_offset: 0,
                        frame_samples: if rate >= 32_000 { 1_152 } else { 576 },
                        held_tag: None,
                    },
                    track,
                ))
            }
            TargetAudioCodec::Vorbis => {
                let channel_order = crate::audio::vorbis_plane_sources(usize::from(channels))
                    .ok_or_else(|| {
                        encode_error(
                            Path::new("vorbis"),
                            format!("Vorbis cannot safely map {channels} channels"),
                        )
                    })?;
                let ch = u8::try_from(channels).map_err(|_| {
                    encode_error(
                        Path::new("vorbis"),
                        format!("Vorbis channel count {channels} exceeds 255"),
                    )
                })?;
                let parts = start_vorbis_encoder(rate, ch, config)?;
                let track = ContainerTrack {
                    codec: VideoCodec::Vorbis,
                    width: None,
                    height: None,
                    channels: Some(channels),
                    sample_rate: Some(rate),
                    config: parts.private,
                    timescale: US_TIMESCALE,
                    presentation_edit: None,
                    pcm_format: None,
                };
                Ok((
                    Self::Vorbis {
                        channels: ch,
                        encoder: Some(Box::new(parts.encoder)),
                        sink: parts.sink,
                        planes: vec![Vec::with_capacity(VORBIS_CHUNK_FRAMES); usize::from(ch)],
                        channel_order,
                        timestamps: VorbisTimestamps::new(rate, parts.bs0, parts.bs1),
                    },
                    track,
                ))
            }
            TargetAudioCodec::Flac => {
                let encoder_config = flac_encoder_config()?;
                let info = flac_streaminfo(rate, channels, 0)?;
                let streaminfo = flac_streaminfo_bytes(&info)?;
                parse_flac_streaminfo(&streaminfo).map_err(|reason| {
                    encode_error(Path::new("flac"), format!("invalid STREAMINFO: {reason}"))
                })?;
                let track = ContainerTrack {
                    codec: VideoCodec::Flac,
                    width: None,
                    height: None,
                    channels: Some(channels),
                    sample_rate: Some(rate),
                    config: streaminfo.to_vec(),
                    timescale: US_TIMESCALE,
                    presentation_edit: None,
                    pcm_format: None,
                };
                Ok((
                    Self::Flac {
                        channels,
                        rate,
                        config: encoder_config,
                        info,
                        frame_number: 0,
                        sample_offset: 0,
                        pending: Vec::with_capacity(
                            FLAC_CHUNK_FRAMES.saturating_mul(usize::from(channels)),
                        ),
                    },
                    track,
                ))
            }
            TargetAudioCodec::Pcm => {
                let track = ContainerTrack {
                    codec: VideoCodec::Pcm,
                    width: None,
                    height: None,
                    channels: Some(channels),
                    sample_rate: Some(rate),
                    config: Vec::new(),
                    timescale: US_TIMESCALE,
                    presentation_edit: None,
                    pcm_format: Some(PcmFormat::S16Le),
                };
                Ok((
                    Self::Pcm {
                        channels,
                        rate,
                        sample_offset: 0,
                        pending: Vec::new(),
                    },
                    track,
                ))
            }
        }
    }

    /// Encodes one resampled chunk and drains every packet that is ready now.
    // One branch per codec keeps timestamp and drain handling explicit.
    #[allow(clippy::too_many_lines)]
    fn push(&mut self, pcm: &[f32]) -> Result<Vec<ContainerPacket>, PipelineError> {
        let mut out = Vec::new();
        match self {
            Self::Aac {
                rate,
                channels,
                encoder,
                sample_offset,
            } => {
                encoder.push_pcm(pcm, *channels, *rate).map_err(|err| {
                    encode_error(Path::new("aac"), format!("AAC encoding failed: {err}"))
                })?;
                let frame_samples = u64::try_from(AAC_FRAME).unwrap_or(u64::MAX);
                loop {
                    match encoder.next_packet() {
                        Ok(packet) => {
                            if packet.data.is_empty() {
                                continue;
                            }
                            let pts = sample_pts_us(*sample_offset, *rate);
                            let next_pts =
                                sample_pts_us(sample_offset.saturating_add(frame_samples), *rate);
                            let duration = u64::try_from(next_pts.saturating_sub(pts))
                                .unwrap_or(1)
                                .max(1);
                            *sample_offset = sample_offset.saturating_add(frame_samples);
                            out.push(ContainerPacket {
                                track: 0,
                                pts,
                                dts: pts,
                                duration,
                                keyframe: true,
                                data: packet.data,
                            });
                        }
                        Err(fc_aac::Error::Eof | fc_aac::Error::Again) => break,
                        Err(err) => {
                            return Err(encode_error(
                                Path::new("aac"),
                                format!("AAC drain failed: {err}"),
                            ));
                        }
                    }
                }
            }
            Self::Mp3 {
                rate,
                channels,
                encoder,
                sample_offset,
                frame_samples,
                held_tag,
            } => {
                encoder.push_pcm_f32(pcm, *channels, *rate).map_err(|err| {
                    encode_error(Path::new("mp3"), format!("MP3 encoding failed: {err}"))
                })?;
                loop {
                    match encoder.next_packet() {
                        Ok(data) => {
                            // The held first packet is the Info/LAME tag
                            // frame: metadata, not audio. Keep it off the
                            // container timeline (zero duration, no sample
                            // offset advance), matching the raw MP3 demuxer,
                            // so it cannot shift every audio packet by one
                            // frame against the video.
                            let first = *sample_offset == 0 && held_tag.is_none();
                            let pts = sample_pts_us(*sample_offset, *rate);
                            let next_pts =
                                sample_pts_us(sample_offset.saturating_add(*frame_samples), *rate);
                            let duration = if first {
                                0
                            } else {
                                u64::try_from(next_pts.saturating_sub(pts))
                                    .unwrap_or(1)
                                    .max(1)
                            };
                            if !first {
                                *sample_offset = sample_offset.saturating_add(*frame_samples);
                            }
                            let packet = ContainerPacket {
                                track: 0,
                                pts,
                                dts: pts,
                                duration,
                                keyframe: true,
                                data,
                            };
                            if first {
                                *held_tag = Some(packet);
                            } else {
                                out.push(packet);
                            }
                        }
                        Err(fc_mp3::Error::Eof | fc_mp3::Error::Again) => break,
                        Err(err) => {
                            return Err(encode_error(
                                Path::new("mp3"),
                                format!("MP3 drain failed: {err}"),
                            ));
                        }
                    }
                }
            }
            Self::Opus {
                channels,
                encoder,
                frame_samples,
                leftover,
                held,
                frames_emitted,
                input_frames,
                ..
            } => {
                *input_frames = input_frames.saturating_add(pcm.len() / usize::from(*channels));
                leftover.extend_from_slice(pcm);
                while leftover.len() >= *frame_samples {
                    let tail = leftover.split_off(*frame_samples);
                    let block = std::mem::replace(leftover, tail);
                    let mut packet = vec![0_u8; MAX_PACKET_BYTES];
                    let count = encoder
                        .encode(&block, OPUS_FRAME, &mut packet)
                        .map_err(|err| {
                            encode_error(Path::new("opus"), format!("Opus encoding failed: {err}"))
                        })?;
                    if count == 0 {
                        return Err(encode_error(
                            Path::new("opus"),
                            "Opus encoder produced an empty packet",
                        ));
                    }
                    let sample_offset = u64::try_from(*frames_emitted)
                        .unwrap_or(u64::MAX)
                        .saturating_mul(u64::try_from(OPUS_FRAME).unwrap_or(u64::MAX));
                    let pts = sample_pts_us(sample_offset, OPUS_RATE);
                    if let Some(mut previous) = held.replace(ContainerPacket {
                        track: 0,
                        pts,
                        dts: pts,
                        duration: 20_000,
                        keyframe: true,
                        data: packet[..count].to_vec(),
                    }) {
                        previous.duration = 20_000;
                        out.push(previous);
                    }
                    *frames_emitted = frames_emitted.saturating_add(1);
                }
            }
            Self::Vorbis {
                channels,
                encoder,
                sink,
                planes,
                channel_order,
                timestamps,
                ..
            } => {
                let ch = usize::from(*channels);
                if pcm.len() / ch == 0 {
                    return Ok(out);
                }
                let encoder = encoder.as_mut().ok_or_else(|| {
                    encode_error(Path::new("vorbis"), "Vorbis encoder was already finished")
                })?;
                // A resampled+remixed push can exceed one encoded block, so feed
                // bounded blocks instead of rejecting the whole chunk: this keeps
                // the reusable planes within their reserved capacity.
                let block_samples = VORBIS_CHUNK_FRAMES.saturating_mul(ch);
                for block in pcm.chunks(block_samples) {
                    if block.len() < ch {
                        continue;
                    }
                    for plane in planes.iter_mut() {
                        plane.clear();
                    }
                    for frame_samples in block.chunks_exact(ch) {
                        for (plane, &source) in planes.iter_mut().zip(*channel_order) {
                            if let Some(&value) = frame_samples.get(source) {
                                plane.push(value);
                            }
                        }
                    }
                    encoder.encode_audio_block(planes.iter()).map_err(|err| {
                        encode_error(
                            Path::new("vorbis"),
                            format!("Vorbis encoding failed: {err}"),
                        )
                    })?;
                }
                for packet in drain_ogg_sink(sink)? {
                    out.push(timestamps.next_packet(packet)?);
                }
            }
            Self::Flac {
                channels,
                rate,
                config,
                info,
                frame_number,
                sample_offset,
                pending,
            } => {
                let ch = usize::from(*channels);
                if ch == 0 || !pcm.len().is_multiple_of(ch) {
                    return Err(encode_error(
                        Path::new("flac"),
                        "FLAC input is not whole interleaved frames",
                    ));
                }
                pending.extend_from_slice(pcm);
                let block_samples = FLAC_CHUNK_FRAMES.saturating_mul(ch);
                while pending.len() >= block_samples {
                    let block: Vec<f32> = pending.drain(..block_samples).collect();
                    let (mut packets, emitted_frames, emitted_samples) = encode_flac_frames(
                        &block,
                        *channels,
                        *rate,
                        *frame_number,
                        *sample_offset,
                        config,
                        info,
                    )?;
                    *frame_number = frame_number.saturating_add(emitted_frames);
                    *sample_offset = sample_offset.saturating_add(emitted_samples);
                    out.append(&mut packets);
                }
            }
            Self::Pcm {
                channels,
                rate,
                sample_offset,
                pending,
            } => {
                let frame_bytes = usize::from(*channels).saturating_mul(2);
                pending.extend_from_slice(&pcm_to_s16le(pcm));
                let block_bytes = frame_bytes.saturating_mul(PCM_CHUNK_FRAMES);
                while pending.len() >= block_bytes {
                    let chunk: Vec<u8> = pending.drain(..block_bytes).collect();
                    let frames = u64::try_from(PCM_CHUNK_FRAMES).unwrap_or(u64::MAX);
                    let pts = sample_pts_us(*sample_offset, *rate);
                    let next = sample_pts_us(sample_offset.saturating_add(frames), *rate);
                    *sample_offset = sample_offset.saturating_add(frames);
                    out.push(ContainerPacket {
                        track: 0,
                        pts,
                        dts: pts,
                        duration: u64::try_from(next.saturating_sub(pts)).unwrap_or(1).max(1),
                        keyframe: true,
                        data: chunk,
                    });
                }
            }
        }
        Ok(out)
    }

    /// Flushes the tail and emits the final Opus packet with the exact
    /// remaining unplayed duration, mirroring `encode_opus_track`.
    ///
    /// `constant_opus_tail` is set for AVI targets: AVI stores one `dwScale`
    /// per stream, so the final packet must declare the same nominal duration
    /// as every other Opus packet or muxing fails after encoding. Other
    /// containers keep the exact tail duration.
    // One branch per codec keeps the flush and tail-duration math explicit.
    #[allow(clippy::too_many_lines)]
    fn finish(&mut self, constant_opus_tail: bool) -> Result<Vec<ContainerPacket>, PipelineError> {
        match self {
            Self::Aac {
                rate,
                encoder,
                sample_offset,
                ..
            } => {
                encoder.finish();
                let frame_samples = u64::try_from(AAC_FRAME).unwrap_or(u64::MAX);
                let mut out = Vec::new();
                loop {
                    match encoder.next_packet() {
                        Ok(packet) => {
                            if packet.data.is_empty() {
                                continue;
                            }
                            let pts = sample_pts_us(*sample_offset, *rate);
                            let next_pts =
                                sample_pts_us(sample_offset.saturating_add(frame_samples), *rate);
                            let duration = u64::try_from(next_pts.saturating_sub(pts))
                                .unwrap_or(1)
                                .max(1);
                            *sample_offset = sample_offset.saturating_add(frame_samples);
                            out.push(ContainerPacket {
                                track: 0,
                                pts,
                                dts: pts,
                                duration,
                                keyframe: true,
                                data: packet.data,
                            });
                        }
                        Err(fc_aac::Error::Eof | fc_aac::Error::Again) => break,
                        Err(err) => {
                            return Err(encode_error(
                                Path::new("aac"),
                                format!("AAC drain failed: {err}"),
                            ));
                        }
                    }
                }
                Ok(out)
            }
            Self::Mp3 {
                rate,
                encoder,
                sample_offset,
                frame_samples,
                held_tag,
                ..
            } => {
                encoder.finish();
                let mut out = Vec::new();
                // `finish()` finalizes the Info tag's frame and byte counts.
                // Replace the held placeholder before the muxer sees it. (The
                // encoder always emits a tag frame now; the fallback keeps
                // the held packet's bytes if that ever changes.)
                if let Some(mut held) = held_tag.take() {
                    if let Some(tag) = encoder.lame_tag_frame() {
                        held.data = tag.to_vec();
                    }
                    out.push(held);
                }
                loop {
                    match encoder.next_packet() {
                        Ok(data) => {
                            let pts = sample_pts_us(*sample_offset, *rate);
                            let next_pts =
                                sample_pts_us(sample_offset.saturating_add(*frame_samples), *rate);
                            let duration = u64::try_from(next_pts.saturating_sub(pts))
                                .unwrap_or(1)
                                .max(1);
                            *sample_offset = sample_offset.saturating_add(*frame_samples);
                            out.push(ContainerPacket {
                                track: 0,
                                pts,
                                dts: pts,
                                duration,
                                keyframe: true,
                                data,
                            });
                        }
                        Err(fc_mp3::Error::Eof | fc_mp3::Error::Again) => break,
                        Err(err) => {
                            return Err(encode_error(
                                Path::new("mp3"),
                                format!("MP3 drain failed: {err}"),
                            ));
                        }
                    }
                }
                Ok(out)
            }
            Self::Opus {
                encoder,
                pre_skip,
                frame_samples,
                leftover,
                held,
                frames_emitted,
                input_frames,
                ..
            } => {
                let mut out = Vec::new();
                let total_frames = input_frames.saturating_add(usize::from(*pre_skip));
                let required = total_frames.div_ceil(OPUS_FRAME).max(1);
                while *frames_emitted < required {
                    let mut block = vec![0.0_f32; *frame_samples];
                    if !leftover.is_empty() {
                        let count = leftover.len().min(*frame_samples);
                        block[..count].copy_from_slice(&leftover[..count]);
                        leftover.drain(..count);
                    }
                    let mut packet = vec![0_u8; MAX_PACKET_BYTES];
                    let count = encoder
                        .encode(&block, OPUS_FRAME, &mut packet)
                        .map_err(|err| {
                            encode_error(Path::new("opus"), format!("Opus encoding failed: {err}"))
                        })?;
                    if count == 0 {
                        return Err(encode_error(
                            Path::new("opus"),
                            "Opus encoder produced an empty packet",
                        ));
                    }
                    let sample_offset = u64::try_from(*frames_emitted)
                        .unwrap_or(u64::MAX)
                        .saturating_mul(u64::try_from(OPUS_FRAME).unwrap_or(u64::MAX));
                    let pts = sample_pts_us(sample_offset, OPUS_RATE);
                    if let Some(mut previous) = held.replace(ContainerPacket {
                        track: 0,
                        pts,
                        dts: pts,
                        duration: 20_000,
                        keyframe: true,
                        data: packet[..count].to_vec(),
                    }) {
                        previous.duration = 20_000;
                        out.push(previous);
                    }
                    *frames_emitted = frames_emitted.saturating_add(1);
                }
                if let Some(mut last) = held.take() {
                    if constant_opus_tail {
                        // AVI cannot represent a per-packet sample count: one
                        // constant `dwScale` covers the whole stream. Declaring
                        // the full frame adds at most 20 ms of silence instead
                        // of making the job fail after the audio was encoded.
                        last.duration = 20_000;
                    } else {
                        let final_frames = total_frames
                            .saturating_sub(
                                frames_emitted.saturating_sub(1).saturating_mul(OPUS_FRAME),
                            )
                            .clamp(1, OPUS_FRAME);
                        last.duration = u64::try_from(final_frames)
                            .unwrap_or(u64::MAX)
                            .saturating_mul(1_000_000)
                            / u64::from(OPUS_RATE);
                    }
                    out.push(last);
                }
                Ok(out)
            }
            Self::Vorbis {
                encoder,
                sink,
                timestamps,
                ..
            } => {
                let encoder = encoder.take().ok_or_else(|| {
                    encode_error(Path::new("vorbis"), "Vorbis encoder was already finished")
                })?;
                let finished = (*encoder).finish().map_err(|err| {
                    encode_error(
                        Path::new("vorbis"),
                        format!("failed to finalize Vorbis stream: {err}"),
                    )
                })?;
                // `finish()` flushes the final EOS page into the sink.
                drop(finished);
                let mut out = Vec::new();
                for packet in drain_ogg_sink(sink)? {
                    out.push(timestamps.next_packet(packet)?);
                }
                Ok(out)
            }
            Self::Flac {
                channels,
                rate,
                config,
                info,
                frame_number,
                sample_offset,
                pending,
            } => {
                if pending.is_empty() {
                    return Ok(Vec::new());
                }
                let (mut out, emitted_frames, emitted_samples) = encode_flac_frames(
                    pending,
                    *channels,
                    *rate,
                    *frame_number,
                    *sample_offset,
                    config,
                    info,
                )?;
                pending.clear();
                *frame_number = frame_number.saturating_add(emitted_frames);
                *sample_offset = sample_offset.saturating_add(emitted_samples);
                for packet in &mut out {
                    packet.track = 0;
                }
                Ok(out)
            }
            Self::Pcm {
                channels,
                rate,
                sample_offset,
                pending,
            } => {
                if pending.is_empty() {
                    return Ok(Vec::new());
                }
                let frame_bytes = usize::from(*channels).saturating_mul(2);
                if frame_bytes == 0 || pending.len() % frame_bytes != 0 {
                    return Err(encode_error(
                        Path::new("pcm"),
                        "PCM tail is not a whole number of frames",
                    ));
                }
                let frames = u64::try_from(pending.len() / frame_bytes).unwrap_or(u64::MAX);
                let pts = sample_pts_us(*sample_offset, *rate);
                let next = sample_pts_us(sample_offset.saturating_add(frames), *rate);
                *sample_offset = sample_offset.saturating_add(frames);
                let data = std::mem::take(pending);
                Ok(vec![ContainerPacket {
                    track: 0,
                    pts,
                    dts: pts,
                    duration: u64::try_from(next.saturating_sub(pts)).unwrap_or(1).max(1),
                    keyframe: true,
                    data,
                }])
            }
        }
    }
}

/// Per-track handoff state shared by the worker and the muxing thread.
struct AudioStreamContext<'a, O: ExecutionObserver> {
    new_index: usize,
    rebase: Option<(i64, i64)>,
    /// AVI stores one constant sample count per Opus stream; its muxer rejects
    /// the variable final duration the encoder otherwise emits.
    constant_opus_tail: bool,
    cancelled: &'a AtomicBool,
    audio_tx: &'a SyncSender<AudioWorkerEvent>,
    /// Caller cancellation, checked at PCM chunk boundaries so a copy-only
    /// video job cannot leave a long audio encode running unnoticed.
    observer: &'a O,
}

/// Shared scratch reservation for one active PCM filter in the streaming
/// audio core, as `(reserve_bytes, output_cap_samples)`.
///
/// `scratch_bytes_upper_bound` charges the filter's internal workspace
/// (including its own output staging). The caller-owned output buffer is
/// charged separately: it holds up to
/// [`AudioPcmFilter::peak_output_upper_bound_frames`] for one
/// `AUDIO_PCM_CHUNK_FRAMES` piece (or the `finish` flush, whichever is
/// larger) and stays live while the resampler consumes it, so it must be
/// reserved out of the resampler's budget before admission. Its retained
/// capacity can reach twice its peak length under `push` growth, hence the
/// factor of two. `output_cap_samples` is the hard per-piece cap the feed
/// path enforces on that buffer.
fn audio_filter_scratch_reserve<A: AudioPcmFilter>(
    filter: &A,
    rate: u32,
    channels: u16,
    effective_speed: f64,
    max_scratch_bytes: usize,
) -> Result<(usize, usize), PipelineError> {
    let workspace = filter.scratch_bytes_upper_bound(rate, channels);
    let output_frames = filter.peak_output_upper_bound_frames(
        AUDIO_PCM_CHUNK_FRAMES,
        channels,
        Some(effective_speed),
    );
    let output_cap_samples = output_frames.saturating_mul(usize::from(channels));
    let output_bytes = output_cap_samples.saturating_mul(std::mem::size_of::<f32>());
    let reserve = workspace.saturating_add(output_bytes.saturating_mul(2));
    if reserve > max_scratch_bytes {
        return Err(PipelineError::AudioFilterFailed {
            reason: format!(
                "audio filter needs {reserve} scratch bytes, exceeding the {max_scratch_bytes}-byte budget"
            ),
        });
    }
    Ok((reserve, output_cap_samples))
}

/// Feeds one bounded piece of post-filter PCM through the resampler, channel
/// remix and encoder in `slice_samples` slices, queueing full packet batches.
#[allow(
    clippy::too_many_arguments,
    reason = "The helper forwards the same explicit resampler/encoder/batch context as the shared encode core"
)]
fn encode_resampler_piece(
    resampler: &mut StreamingResampler,
    encoder: &mut StreamingAudioEncoder,
    batch: &mut Vec<ContainerPacket>,
    from_channels: usize,
    to_channels: u16,
    piece: &[f32],
    slice_samples: usize,
    queue_batch: &mut dyn FnMut(&mut Vec<ContainerPacket>),
) -> Result<(), PipelineError> {
    for slice in piece.chunks(slice_samples.max(1)) {
        let encoded_chunk = resampler.push(slice)?;
        if encoded_chunk.is_empty() {
            continue;
        }
        let remixed = mix_to_channels(&encoded_chunk, from_channels, usize::from(to_channels))?;
        batch.extend(encoder.push(&remixed)?);
        if batch.len() >= AUDIO_PACKET_BATCH_SIZE {
            queue_batch(batch);
        }
    }
    Ok(())
}

/// Shared streaming audio encoder core. `feed` supplies normalized `f32`
/// chunks; it is either the bounded demux/decoder path for source tracks or the
/// bounded in-memory path for an external audio file. Resampling, channel
/// mixing, batching and the cancellation handshake are identical for both.
// Decoder, resampler, channel mixer and encoder state are deliberately owned
// by one callback: splitting them would hide the bounded queue lifecycle and
// the exact point where a cancelled consumer stops the producer.
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "The shared encode core owns the decoder, resampler, mixer and queue handshake so their bounded lifecycle stays explicit"
)]
fn transcode_pcm_audio_stream<F, A: AudioPcmFilter, O: ExecutionObserver>(
    path: &Path,
    target: TargetAudioCodec,
    config: AudioEncodeConfig,
    presentation_edit: Option<TrackPresentation>,
    ctx: &AudioStreamContext<'_, O>,
    feed: F,
    audio_filter: &A,
    max_scratch_bytes: usize,
    effective_speed: f64,
    trim_origin_us: i64,
) -> Result<(), PipelineError>
where
    F: FnOnce(
        &mut dyn FnMut(&[f32], u32, u16, u64) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError>,
{
    let mut encoder: Option<StreamingAudioEncoder> = None;
    let mut resampler: Option<StreamingResampler> = None;
    let mut target_channels: Option<u16> = None;
    let mut source_channels: Option<usize> = None;
    let mut source_rate: Option<u32> = None;
    let mut filter_state: Option<A::State> = None;
    let mut filter_scratch: Vec<f32> = Vec::new();
    // Hard cap on `filter_scratch` from the admission reserve: a piece (or
    // the finish flush) that exceeds it fails instead of growing the shared
    // working set past the admitted budget.
    let mut filter_output_cap_samples: usize = 0;
    // Reused across every PCM chunk: a trim must not allocate a fresh buffer
    // per chunk on a long track.
    let mut trim_scratch: Vec<f32> = Vec::new();
    let mut batch = Vec::with_capacity(AUDIO_PACKET_BATCH_SIZE);
    let cancelled = ctx.cancelled;
    // Any active PCM filter must run: trim, speed and volume are all real
    // sample transformations. Speed sync still uses the dedicated eligibility
    // predicate for timeline admission; it is a subset of `is_active()`.
    let run_filter = audio_filter.is_active();
    let trim = audio_filter.trim();
    let mut pcm_frame_index = 0_u64;
    let mut trim_kept_frames = 0_u64;

    let mut queue_batch = |batch: &mut Vec<ContainerPacket>| {
        if ctx.observer.is_cancelled() {
            cancelled.store(true, Ordering::Release);
        }
        if batch.is_empty() || cancelled.load(Ordering::Acquire) {
            return;
        }
        let mut ready = std::mem::replace(batch, Vec::with_capacity(AUDIO_PACKET_BATCH_SIZE));
        for packet in &mut ready {
            packet.track = ctx.new_index;
        }
        if let Some((track_origin, origin)) = ctx.rebase {
            rebase_encoded_packets(&mut ready, track_origin, origin);
        }
        if ctx
            .audio_tx
            .send(AudioWorkerEvent::PacketBatch(ready))
            .is_err()
        {
            // The consumer stopped; unblock the producer cleanly.
            cancelled.store(true, Ordering::Release);
        }
    };

    let mut process = |pcm: &[f32],
                       rate: u32,
                       channels: u16,
                       first_frame_index: u64|
     -> Result<(), PipelineError> {
        if ctx.observer.is_cancelled() {
            cancelled.store(true, Ordering::Release);
        }
        if cancelled.load(Ordering::Acquire) {
            return Ok(());
        }
        // `first_frame_index` numbers the first sample of this chunk on the
        // original decoded grid. Edit filtering may have removed earlier
        // samples, so counting only the frames handed to this callback would
        // restart the trim clock at the wrong grid point.
        pcm_frame_index = first_frame_index;
        if encoder.is_none() {
            if channels == 0 || rate == 0 {
                return Err(encode_error(
                    path,
                    "audio track has no valid rate or channels",
                ));
            }
            let to_rate = configured_audio_rate(target, rate, config);
            let to_channels = configured_audio_channels(channels, config);
            target_channels = Some(to_channels);
            source_channels = Some(usize::from(channels));
            source_rate = Some(rate);
            let (built, mut track) =
                StreamingAudioEncoder::start(target, to_channels, to_rate, config)?;
            track.presentation_edit = presentation_edit.map(|edit| {
                if let Some((_, origin)) = ctx.rebase {
                    edit.shifted(origin.saturating_neg())
                } else {
                    edit
                }
            });
            if ctx
                .audio_tx
                .send(AudioWorkerEvent::TrackHeader {
                    new_index: ctx.new_index,
                    track,
                })
                .is_err()
            {
                cancelled.store(true, Ordering::Release);
                return Ok(());
            }
            // The filter state and its caller-owned output buffer coexist
            // with the resampler, so reserve both bounds out of the
            // resampler's budget before the engine is sized.
            let (filter_reserve, output_cap) = if run_filter {
                audio_filter_scratch_reserve(
                    audio_filter,
                    rate,
                    channels,
                    effective_speed,
                    max_scratch_bytes,
                )?
            } else {
                (0, 0)
            };
            filter_output_cap_samples = output_cap;
            // The pipeline trim scratch holds at most one decoder chunk and
            // stays live while the filter and resampler run.
            let trim_reserve = if trim.is_some() {
                AUDIO_PCM_CHUNK_FRAMES
                    .saturating_mul(usize::from(channels))
                    .saturating_mul(std::mem::size_of::<f32>())
                    .saturating_mul(2)
            } else {
                0
            };
            let created = StreamingResampler::new(
                usize::from(channels),
                usize::from(to_channels),
                rate,
                to_rate,
                max_scratch_bytes
                    .saturating_sub(filter_reserve)
                    .saturating_sub(trim_reserve),
            )?;
            // The filter's own staging is capped by what the admitted
            // resampler left of the shared budget, so the two owners'
            // internal caps sum to the same cap instead of each seeing all
            // of it.
            let resampler_peak = created.working_set_bytes();
            resampler = Some(created);
            if run_filter {
                filter_state = Some(
                    audio_filter
                        .new_state_with_max_bytes(
                            rate,
                            channels,
                            Some(effective_speed),
                            max_scratch_bytes
                                .saturating_sub(resampler_peak)
                                .saturating_sub(trim_reserve),
                        )
                        .map_err(|err| PipelineError::AudioFilterFailed {
                            reason: err.to_string(),
                        })?,
                );
            }
            encoder = Some(built);
        } else if let Some(expected) = source_channels
            && usize::from(channels) != expected
        {
            return Err(encode_error(
                path,
                format!("audio channel count changed mid-stream from {expected} to {channels}"),
            ));
        } else if let Some(expected) = source_rate
            && rate != expected
        {
            return Err(encode_error(
                path,
                format!("audio sample rate changed mid-stream from {expected} to {rate}"),
            ));
        }
        let resampler = resampler
            .as_mut()
            .ok_or_else(|| encode_error(path, "resampler was not initialized"))?;
        // A trim addresses the shared file timeline, so select frames by their
        // absolute presentation time before speed/volume are applied.
        let pcm = if let Some(trim) = trim {
            let channels_usize = usize::from(channels);
            let frames = pcm.len().checked_div(channels_usize).unwrap_or(0);
            trim_scratch.clear();
            for frame in 0..frames {
                let index = pcm_frame_index.saturating_add(frame as u64);
                let pts_us = audio_trim_sample_pts(index, rate, trim_origin_us);
                if trim.contains(pts_us) {
                    let start = frame.saturating_mul(channels_usize);
                    if let Some(samples) = pcm.get(start..start.saturating_add(channels_usize)) {
                        trim_scratch.extend_from_slice(samples);
                        trim_kept_frames = trim_kept_frames.saturating_add(1);
                    }
                }
            }
            if trim_scratch.is_empty() {
                return Ok(());
            }
            trim_scratch.as_slice()
        } else {
            pcm
        };
        // Same-rate passthrough has no engine block; keep multi-frame pieces.
        let slice_frames = if resampler.chunk_in == 0 {
            AUDIO_PCM_CHUNK_FRAMES
        } else {
            resampler.chunk_in
        };
        let slice_samples = slice_frames.max(1).saturating_mul(usize::from(channels));
        let to_channels = target_channels
            .ok_or_else(|| encode_error(path, "audio channel layout was not initialized"))?;
        let encoder = encoder
            .as_mut()
            .ok_or_else(|| encode_error(path, "audio encoder was not initialized"))?;
        if run_filter {
            // Stream one bounded piece at a time: the filter output for a
            // piece is consumed by the resampler before the next piece is
            // produced, so `filter_scratch` never holds more than the
            // admitted per-piece cap (a slowdown can expand one piece many
            // times, but never accumulate expansions across pieces).
            let state = filter_state
                .as_mut()
                .ok_or_else(|| encode_error(path, "audio filter was not initialized"))?;
            let chunk = AUDIO_PCM_CHUNK_FRAMES
                .saturating_mul(usize::from(channels))
                .max(1);
            for piece in pcm.chunks(chunk) {
                filter_scratch.clear();
                audio_filter
                    .push(state, piece, &mut filter_scratch)
                    .map_err(|err| PipelineError::AudioFilterFailed {
                        reason: err.to_string(),
                    })?;
                // Length and retained capacity are both enforced at this
                // boundary: the reserve charged twice the declared peak
                // length, so a filter that reserves beyond that in the
                // caller's buffer fails here instead of silently coexisting
                // with the admitted resampler over budget.
                if filter_scratch.len() > filter_output_cap_samples
                    || filter_scratch.capacity() > filter_output_cap_samples.saturating_mul(2)
                    || filter_scratch.len() > AUDIO_FILTER_MAX_SAMPLES
                {
                    return Err(encode_error(
                        path,
                        "filtered audio exceeds the admitted scratch budget",
                    ));
                }
                encode_resampler_piece(
                    resampler,
                    encoder,
                    &mut batch,
                    usize::from(channels),
                    to_channels,
                    &filter_scratch,
                    slice_samples,
                    &mut queue_batch,
                )?;
            }
        } else {
            if pcm.len() > AUDIO_FILTER_MAX_SAMPLES {
                return Err(encode_error(
                    path,
                    "filtered audio exceeds the 512 MiB per-file limit",
                ));
            }
            encode_resampler_piece(
                resampler,
                encoder,
                &mut batch,
                usize::from(channels),
                to_channels,
                pcm,
                slice_samples,
                &mut queue_batch,
            )?;
        }
        Ok(())
    };

    feed(&mut process)?;

    // Cancellation wins over an empty selection: a sibling video failure stops
    // the decoder before it reaches the trim window, so zero retained samples
    // there are a consequence of the abort, not a bad trim. Reporting the
    // trim error first would replace the original video error at `join`.
    if cancelled.load(Ordering::Acquire) {
        return Ok(());
    }
    if let Some(trim) = trim
        && trim_kept_frames == 0
    {
        return Err(encode_error(
            path,
            format!("trim {trim} selects no audio samples from this track"),
        ));
    }
    let encoder = encoder
        .as_mut()
        .ok_or_else(|| encode_error(path, "audio track decoded to no audio"))?;
    if let Some(resampler) = resampler.as_mut() {
        if run_filter {
            let state = filter_state
                .as_mut()
                .ok_or_else(|| encode_error(path, "audio filter was not initialized"))?;
            filter_scratch.clear();
            audio_filter
                .finish(state, &mut filter_scratch)
                .map_err(|err| PipelineError::AudioFilterFailed {
                    reason: err.to_string(),
                })?;
            if filter_scratch.len() > filter_output_cap_samples
                || filter_scratch.capacity() > filter_output_cap_samples.saturating_mul(2)
                || filter_scratch.len() > AUDIO_FILTER_MAX_SAMPLES
            {
                return Err(encode_error(
                    path,
                    "filtered audio exceeds the admitted scratch budget",
                ));
            }
            if !filter_scratch.is_empty() {
                let from_channels = source_channels
                    .ok_or_else(|| encode_error(path, "audio input layout was not initialized"))?;
                let to_channels = target_channels.ok_or_else(|| {
                    encode_error(path, "audio channel layout was not initialized")
                })?;
                let slice_frames = if resampler.chunk_in == 0 {
                    AUDIO_PCM_CHUNK_FRAMES
                } else {
                    resampler.chunk_in
                };
                let slice_samples = slice_frames.max(1).saturating_mul(from_channels);
                encode_resampler_piece(
                    resampler,
                    encoder,
                    &mut batch,
                    from_channels,
                    to_channels,
                    &filter_scratch,
                    slice_samples,
                    &mut queue_batch,
                )?;
            }
        }
        // Drain the resampler tail in bounded blocks straight through the
        // remix and encoder; the aggregate tail is never accumulated.
        let to_channels = target_channels
            .ok_or_else(|| encode_error(path, "audio channel layout was not initialized"))?;
        let from_channels = source_channels
            .ok_or_else(|| encode_error(path, "audio input layout was not initialized"))?;
        resampler.finish(&mut |tail| {
            let remixed = mix_to_channels(tail, from_channels, usize::from(to_channels))?;
            batch.extend(encoder.push(&remixed)?);
            if batch.len() >= AUDIO_PACKET_BATCH_SIZE {
                queue_batch(&mut batch);
            }
            Ok(())
        })?;
    }
    batch.extend(encoder.finish(ctx.constant_opus_tail)?);
    queue_batch(&mut batch);
    Ok(())
}

/// Full streaming audio path for a source track: decode in bounded PCM chunks,
/// resample incrementally, encode into batches and hand them to the muxing
/// thread with backpressure.
#[allow(
    clippy::too_many_arguments,
    reason = "The source-track path forwards the same explicit codec, timing and filter context as the shared encode core"
)]
fn transcode_audio_track_streaming<A: AudioPcmFilter, O: ExecutionObserver>(
    path: &Path,
    source_track: &ContainerTrack,
    track_packets: &[ContainerPacket],
    target: TargetAudioCodec,
    config: AudioEncodeConfig,
    ctx: &AudioStreamContext<'_, O>,
    track_origin: i64,
    timeline_origin: i64,
    audio_filter: &A,
    max_scratch_bytes: usize,
    effective_speed: f64,
    speed_changed: bool,
) -> Result<(), PipelineError> {
    let cancelled = ctx.cancelled;
    // Speed and trim both rewrite the PCM itself, so a source edit must not be
    // applied a second time by the muxer on the output track.
    let trim = audio_filter.trim();
    let header_edit = if speed_changed || trim.is_some() {
        None
    } else {
        source_track.presentation_edit
    };
    let edit = source_track.presentation_edit;
    let decoded_origin = audio_decoded_origin(source_track, track_origin);
    let mut frame_index = 0_u64;
    transcode_pcm_audio_stream(
        path,
        target,
        config,
        header_edit,
        ctx,
        |emit| {
            decode_audio_track_chunks(
                path,
                source_track,
                track_packets,
                cancelled,
                |pcm, rate, channels| {
                    // Both speed and trim rewrite the PCM itself, so the source
                    // edit must be applied here whenever either runs. Leaving
                    // edit-hidden samples in the stream would let the trim
                    // select raw samples outside the edit (the header edit is
                    // removed below), and the origin handed to the encoder
                    // would still describe the first *audible* sample.
                    let frame_count = |samples: &[f32]| {
                        u64::try_from(
                            samples
                                .len()
                                .checked_div(usize::from(channels))
                                .unwrap_or(0),
                        )
                        .unwrap_or(u64::MAX)
                    };
                    if (!speed_changed && trim.is_none()) || edit.is_none() || rate == 0 {
                        let first = frame_index;
                        frame_index = frame_index.saturating_add(frame_count(pcm));
                        return emit(pcm, rate, channels, first);
                    }
                    let Some(edit) = edit else {
                        let first = frame_index;
                        frame_index = frame_index.saturating_add(frame_count(pcm));
                        return emit(pcm, rate, channels, first);
                    };
                    let end_us = presentation_edit_end(edit);
                    let frames = usize::try_from(frame_count(pcm)).unwrap_or(usize::MAX);
                    let mut kept = Vec::with_capacity(pcm.len());
                    let mut first_kept_frame = None;
                    for frame in 0..frames {
                        let original = frame_index.saturating_add(frame as u64);
                        let offset_us =
                            u128::from(original).saturating_mul(1_000_000) / u128::from(rate);
                        let pts_us = i64::try_from(offset_us)
                            .unwrap_or(i64::MAX)
                            .saturating_add(decoded_origin);
                        let visible =
                            pts_us >= edit.start_us && end_us.is_none_or(|end| pts_us < end);
                        if visible {
                            let start = frame.saturating_mul(usize::from(channels));
                            let stop = start.saturating_add(usize::from(channels));
                            if let Some(samples) = pcm.get(start..stop) {
                                kept.extend_from_slice(samples);
                                if first_kept_frame.is_none() {
                                    first_kept_frame = Some(original);
                                }
                            }
                        }
                    }
                    frame_index =
                        frame_index.saturating_add(u64::try_from(frames).unwrap_or(u64::MAX));
                    let Some(first) = first_kept_frame else {
                        return Ok(());
                    };
                    emit(&kept, rate, channels, first)
                },
            )
        },
        audio_filter,
        max_scratch_bytes,
        effective_speed,
        if trim.is_some() {
            // The trim selector uses the original decoded grid: sample `n`
            // carries `n * 1_000_000 / rate` from the decoded origin. An edit
            // only gates visibility, it must not restart that grid.
            decoded_origin.saturating_sub(timeline_origin)
        } else {
            decoded_origin.saturating_sub(ctx.rebase.map_or(0, |(_, origin)| origin))
        },
    )
}

/// Streaming encode path for a decoded external audio file. The PCM is already
/// normalized `f32`; it is handed to the same resampler/encoder core in bounded
/// chunks so a large source cannot pin more than one working block at a time.
#[allow(
    clippy::too_many_arguments,
    reason = "The external-audio path forwards the same explicit codec, timing and filter context as the shared encode core"
)]
fn transcode_external_audio_stream<A: AudioPcmFilter, O: ExecutionObserver>(
    path: &Path,
    pcm: &[f32],
    rate: u32,
    channels: u16,
    target: TargetAudioCodec,
    config: AudioEncodeConfig,
    ctx: &AudioStreamContext<'_, O>,
    audio_filter: &A,
    max_scratch_bytes: usize,
    effective_speed: f64,
) -> Result<(), PipelineError> {
    let channels_usize = usize::from(channels);
    if channels_usize == 0 || rate == 0 || pcm.is_empty() {
        return Err(decode_error(
            path,
            "external audio has no decodable samples",
        ));
    }
    let chunk_samples = AUDIO_PCM_CHUNK_FRAMES.saturating_mul(channels_usize);
    transcode_pcm_audio_stream(
        path,
        target,
        config,
        None,
        ctx,
        |emit| {
            let mut frame_index = 0_u64;
            for chunk in pcm.chunks(chunk_samples.max(1)) {
                if ctx.cancelled.load(Ordering::Acquire) {
                    break;
                }
                emit(chunk, rate, channels, frame_index)?;
                frame_index = frame_index.saturating_add(
                    u64::try_from(chunk.len().checked_div(channels_usize).unwrap_or(0))
                        .unwrap_or(u64::MAX),
                );
            }
            Ok(())
        },
        audio_filter,
        max_scratch_bytes,
        effective_speed,
        0,
    )
}

fn input_size(path: &Path) -> u64 {
    fs::metadata(path).map_or(0, |meta| meta.len())
}

pub(crate) fn enforce_decoded_budget(path: &Path, bytes: u64) -> Result<(), PipelineError> {
    if bytes > MAX_DECODED_BYTES_PER_TRACK {
        return Err(decode_error(
            path,
            format!(
                "decoded track needs {bytes} bytes, exceeding the {MAX_DECODED_BYTES_PER_TRACK}-byte per-track budget"
            ),
        ));
    }
    Ok(())
}

/// Checks the live PCM working set before a decoded slice is appended: the
/// `f32` samples still retained in `chunk` plus the incoming slice's samples.
/// Samples already handed to the caller were drained from `chunk`, so source
/// duration never contributes to the cap.
fn enforce_live_pcm_budget(
    path: &Path,
    chunk: &[f32],
    incoming_samples: u64,
) -> Result<(), PipelineError> {
    let retained = u64::try_from(chunk.len()).unwrap_or(u64::MAX);
    enforce_decoded_budget(
        path,
        retained.saturating_add(incoming_samples).saturating_mul(4),
    )
}

/// Source planes are retained by the decoder before any filter runs, while an
/// active spatial filter allocates a second set at the target geometry. Both
/// working sets must fit the per-track budget independently.
#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DecodedByteEstimates {
    source_bytes: u64,
    target_bytes: u64,
}

fn estimated_plane_bytes(width: u32, height: u32, packet_count: usize) -> u64 {
    let bytes_per_frame = u64::from(width)
        .saturating_mul(u64::from(height))
        .saturating_mul(3)
        / 2_u64;
    bytes_per_frame.saturating_mul(u64::try_from(packet_count).unwrap_or(u64::MAX))
}

/// Live source buffers of one decoded frame. A normal video decoder reuses an
/// NV12 packing buffer plus one planar frame (3 bytes/pixel), but an animation
/// decoder (GIF/APNG/WebP) holds an RGBA canvas plus a separate frame buffer
/// (8 bytes/pixel) before the first frame reaches the encoder. Charge the
/// larger figure so admission covers both; source *duration* never contributes.
fn streaming_source_working_bytes(width: u32, height: u32) -> u64 {
    u64::from(width)
        .saturating_mul(u64::from(height))
        .saturating_mul(8)
}

#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
#[cfg(test)]
fn estimated_decoded_bytes<F: SpatialFilter>(
    track: &ContainerTrack,
    packet_count: usize,
    filter: &F,
) -> Result<DecodedByteEstimates, PipelineError> {
    let src_width = u32::from(track.width.unwrap_or(0));
    let src_height = u32::from(track.height.unwrap_or(0));
    let source_bytes = estimated_plane_bytes(src_width, src_height, packet_count);
    // An active filter may upscale every decoded frame, so budget the filtered
    // geometry too. Downscaling keeps the source planes as the binding limit.
    // An unresolvable scale is an error here — never fall back to source size.
    let target_bytes = if filter.is_active() {
        let (width, height) = filter.target_dimensions(src_width, src_height)?;
        estimated_plane_bytes(width, height, packet_count)
    } else {
        source_bytes
    };
    Ok(DecodedByteEstimates {
        source_bytes,
        target_bytes,
    })
}

/// Moves packets that already carry source timestamps onto the one file-level
/// origin shared by copied, encoded and NVENC tracks.
fn rebase_source_packets(packets: &mut [ContainerPacket], origin: i64) {
    let offset = origin.saturating_neg();
    for packet in packets {
        packet.pts = packet.pts.saturating_add(offset);
        packet.dts = packet.dts.saturating_add(offset);
    }
}

/// Moves packets whose timeline starts at zero relative to their source track
/// (CPU video and decoded audio) onto that same file-level origin.
fn rebase_encoded_packets(packets: &mut [ContainerPacket], track_origin: i64, origin: i64) {
    let offset = track_origin.saturating_sub(origin);
    for packet in packets {
        packet.pts = packet.pts.saturating_add(offset);
        packet.dts = packet.dts.saturating_add(offset);
    }
}

/// Shared post-encode finalizer for hardware video tracks (NVENC and
/// `MediaCodec`): drops/keeps the source presentation edit, rebases packets
/// onto the file timeline, remaps track indices and attaches the track.
#[allow(
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    reason = "the finalizer is the single seam where both hardware backends hand a finished track to the muxer"
)]
fn finalize_hw_encoded_track(
    mut stream: EncodedVideoStream,
    frames: u64,
    device: String,
    job: &VideoEncodeJob,
    temporal_active: bool,
    trim_active: bool,
    needs_rebase: bool,
    speed_changed: bool,
    origin: i64,
    lead_in: i64,
    scaled_lead_in: i64,
    tracks: &mut [Option<ContainerTrack>],
    packets: &mut Vec<ContainerPacket>,
    frames_processed: &mut u64,
    hardware_device: &mut Option<String>,
) {
    // The temporal decoder already trimmed and rebased frames to the visible
    // edit interval; keeping the source edit would apply it twice and start late.
    stream.track.presentation_edit = if temporal_active {
        None
    } else {
        job.source_track.presentation_edit
    };
    if needs_rebase && !speed_changed {
        // Copied/NVENC packets already carry source timestamps: move them onto
        // the file-level origin. Temporal output starts at zero relative to the
        // first kept frame, so rebase it from that frame's source position so a
        // leading gap stays aligned with the other tracks.
        if temporal_active {
            // A trim clock already emits trim-relative PTS, so adding a second
            // lead-in would shift the video away from trimmed audio. Without a
            // trim the first visible frame's source position is the lead-in.
            let (lead_in, base) = if trim_active {
                (0, 0)
            } else {
                // The clock emits file-relative PTS, so subtract the shared
                // origin exactly once.
                (lead_in, origin)
            };
            rebase_encoded_packets(&mut stream.packets, lead_in, base);
        } else {
            rebase_source_packets(&mut stream.packets, origin);
        }
        stream.track.presentation_edit = stream
            .track
            .presentation_edit
            .map(|edit| edit.shifted(origin.saturating_neg()));
    } else if speed_changed {
        // Scale the lead-in by the same factor the temporal clock applies to
        // video frames so audio retimed by `effective_speed` stays in sync.
        rebase_encoded_packets(&mut stream.packets, scaled_lead_in, 0);
    }
    for packet in &mut stream.packets {
        packet.track = job.new_index;
    }
    if let Some(slot) = tracks.get_mut(job.new_index) {
        *slot = Some(stream.track);
    }
    packets.extend(stream.packets);
    *frames_processed = frames_processed.saturating_add(frames);
    if hardware_device.is_none() {
        *hardware_device = Some(device);
    }
}

/// Scales a track's visible lead-in onto the sped-up timeline. The casts are
/// bounded by the container's microsecond timestamp range and a speed factor
/// validated at the domain boundary.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "Timestamps are container microseconds and the speed is domain-validated, so the f64 round-trip stays within i64"
)]
pub(crate) fn speed_scaled_shift(
    visible_start: i64,
    min_visible_origin: i64,
    effective_speed: f64,
) -> i64 {
    if !effective_speed.is_finite() || effective_speed <= 0.0 {
        return 0;
    }
    let scaled = (visible_start.saturating_sub(min_visible_origin)) as f64 / effective_speed;
    scaled.round().clamp(i64::MIN as f64, i64::MAX as f64) as i64
}

/// Video lead-in applied after a speed change.
///
/// A trim clock already rebases kept frames onto the trim start and offsets
/// them by their scaled distance from it, so the rebase here must be zero:
/// adding the gap a second time shifts video against unshifted audio. Without
/// a trim the first visible frame's source position is scaled from the shared
/// earliest visible origin.
fn speed_scaled_video_lead_in(
    lead_in: i64,
    min_visible_origin: i64,
    trim_active: bool,
    effective_speed: f64,
) -> i64 {
    if trim_active {
        0
    } else {
        speed_scaled_shift(lead_in, min_visible_origin, effective_speed)
    }
}

/// The CPU encoder normalises its first packet to zero by subtracting the
/// first frame's PTS (the `StreamPacketAssembler` emits it that way). A trim
/// clock already carries the
/// trim-relative, speed-scaled first-frame offset on that frame, so the
/// rebase must restore exactly what the encoder removed. NVENC keeps the
/// timing PTS directly and never needs this correction.
fn cpu_video_speed_lead_in(
    first_frame_pts: Option<i64>,
    trim_active: bool,
    scaled_lead_in: i64,
) -> i64 {
    if trim_active {
        first_frame_pts
            .filter(|pts| *pts > i64::from(i32::MIN))
            .unwrap_or(0)
    } else {
        scaled_lead_in
    }
}

/// A filtered audio stream can only follow a changed video timeline when the
/// filter both runs (`is_active`) and retimes PCM itself (`supports_speed_sync`).
/// Admission and the streaming encoder share this predicate: a filter that
/// advertises support while reporting inactive would be admitted yet never
/// receive the override, leaving only the track origin shifted while the PCM
/// kept its original length.
fn audio_speed_sync_eligible<A: AudioPcmFilter>(audio_filter: &A, speed_changed: bool) -> bool {
    speed_changed && audio_filter.supports_speed_sync() && audio_filter.is_active()
}

/// Validates a kept-audio retiming factor before any worker starts. A conform
/// ratio can imply a speed outside the audio filter's domain (30 fps conformed
/// to 1 fps is 1/30x, below `SpeedFactor::MIN`); otherwise the filter fails
/// only after decoding and after a track header has already been sent.
fn validate_kept_audio_speed(
    effective_speed: f64,
    src_fps: Option<RationalFps>,
) -> Result<(), PipelineError> {
    if (SpeedFactor::MIN..=SpeedFactor::MAX).contains(&effective_speed) {
        return Ok(());
    }
    let supported = src_fps.map_or_else(String::new, |fps| {
        format!(
            " (supported target rates for this source: {}..={} fps)",
            fps.as_f64() * SpeedFactor::MIN,
            fps.as_f64() * SpeedFactor::MAX
        )
    });
    Err(PipelineError::TemporalFilterFailed {
        reason: format!(
            "video speed {effective_speed}x is outside the audio retiming range {}..={}x{supported}; choose a closer target frame rate or pass --acodec none",
            SpeedFactor::MIN,
            SpeedFactor::MAX
        ),
    })
}

/// Admits a changed timeline only when the surviving audio can actually follow
/// it. Range and eligibility are checked up front so no worker decodes a file
/// that cannot be written correctly.
fn admit_kept_audio_timeline<A: AudioPcmFilter>(
    audio_filter: &A,
    effective_speed: f64,
    src_fps: Option<RationalFps>,
    keeps_audio: bool,
    speed_changed: bool,
) -> Result<(), PipelineError> {
    if !keeps_audio || !speed_changed {
        return Ok(());
    }
    validate_kept_audio_speed(effective_speed, src_fps)?;
    if !audio_speed_sync_eligible(audio_filter, speed_changed) {
        return Err(PipelineError::TemporalFilterFailed {
            reason: "the selected audio filter cannot sync audio to the video speed; pass --acodec none to drop audio".to_owned(),
        });
    }
    Ok(())
}

/// Microseconds of audio one PCM packet carries. Prefer the container duration;
/// fall back to the payload length when a demuxer leaves `duration` unset so a
/// real hole in the presentation timeline is still detected.
fn pcm_packet_covered_us(packet: &ContainerPacket, track: &ContainerTrack) -> i64 {
    if packet.duration > 0 {
        return i64::try_from(packet.duration).unwrap_or(i64::MAX);
    }
    let Some(rate) = track.sample_rate.filter(|&rate| rate > 0) else {
        return 0;
    };
    let Some(format) = track.pcm_format else {
        return 0;
    };
    let bytes_per_frame = usize::from(format.bytes_per_sample())
        .saturating_mul(usize::from(track.channels.unwrap_or(2).max(1)));
    if bytes_per_frame == 0 {
        return 0;
    }
    let frames = u64::try_from(packet.data.len() / bytes_per_frame).unwrap_or(u64::MAX);
    i64::try_from(
        frames
            .saturating_mul(1_000_000)
            .saturating_div(u64::from(rate)),
    )
    .unwrap_or(i64::MAX)
}

/// Detects a hole between adjacent audio packets on the demux timeline. Every
/// decoder (PCM and encoded alike) concatenates decoded samples without
/// reproducing packet PTS gaps, so a speed/edit path or a trim selector that
/// numbers decoded frames from a continuous index would misplace (or drop)
/// every segment after the hole.
fn audio_track_has_pts_gap(track: &ContainerTrack, packets: &[&ContainerPacket]) -> bool {
    let tolerance = i64::try_from(PCM_PTS_GAP_TOLERANCE_US).unwrap_or(i64::MAX);
    let mut previous_end: Option<i64> = None;
    for packet in decode_order(packets) {
        let covered = pcm_packet_covered_us(packet, track);
        // An encoded packet with no duration gives no reliable end: do not
        // infer a gap from an unknown coverage, or normal VBR audio is rejected.
        if covered <= 0 {
            previous_end = None;
            continue;
        }
        if previous_end.is_some_and(|end| packet.pts.saturating_sub(end) > tolerance) {
            return true;
        }
        previous_end = Some(packet.pts.saturating_add(covered).max(packet.pts));
    }
    false
}

/// Rejects an audio timeline rewrite when the source has PTS gaps.
///
/// `decode_audio_track_chunks` concatenates packet payloads without retaining
/// their PTS gaps, and both the speed/edit path and the trim selector locate a
/// sample by numbering decoded frames from a continuous `frame_index`. A gapped
/// source cannot be located that way: two 1-second packets at PTS 0 and 3 s
/// would be treated as one continuous 2-second stream. Encoded tracks are
/// decoded and concatenated through the same path, so a trim on a gapped FLAC
/// or AAC stream must be rejected too. Rather than write a silently mis-timed
/// or wrong-length track, refuse before any worker starts.
fn reject_gapped_audio_rewrite(
    media: &ContainerMedia,
    audio_action: AudioTrackAction,
    speed_changed: bool,
    trim_active: bool,
) -> Result<(), PipelineError> {
    // Dropped audio is never rewritten, and copied packets keep their own PTS
    // gaps (only the track origin moves), so neither can be mis-timed here.
    if audio_action == AudioTrackAction::Drop
        || (trim_active && audio_action == AudioTrackAction::Copy)
        || !(speed_changed || trim_active)
    {
        return Ok(());
    }
    for (index, track) in media.tracks.iter().enumerate() {
        if !track.codec.is_audio() {
            continue;
        }
        // A speed change only rewrites audio through the edit path when there
        // is an edit to apply. A trim always rewrites audio by frame index,
        // including encoded tracks whose decoded samples lose their packet
        // timestamps.
        if !trim_active && track.presentation_edit.is_none() {
            continue;
        }
        let packets: Vec<&ContainerPacket> = media
            .packets
            .iter()
            .filter(|packet| packet.track == index)
            .collect();
        if audio_track_has_pts_gap(track, &packets) {
            return Err(PipelineError::TemporalFilterFailed {
                reason: "speed/trim editing cannot be applied to a gapped audio source: decoded audio has no PTS gaps, so samples would be mis-timed or dropped; use a gapless source or pass --acodec none".to_owned(),
            });
        }
    }
    Ok(())
}

/// Detects non-uniform presentation cadence from consecutive PTS deltas.
/// Container microsecond rounding is tolerated; a long hold or mixed cadence
/// is not. A stream like this cannot be described by its median-derived FPS,
/// so a conform clock's "1 frame per source frame at target rate" timeline
/// differs from the rate used to retime the audio.
fn has_non_uniform_frame_durations<P: Borrow<ContainerPacket>>(packets: &[P]) -> bool {
    if packets.len() < 3 {
        return false;
    }
    let mut pts: Vec<i64> = packets
        .iter()
        .map(|packet| borrowed_packet(packet).pts)
        .collect();
    pts.sort_unstable();
    let mut deltas: Vec<u64> = Vec::with_capacity(pts.len() - 1);
    for pair in pts.windows(2) {
        let delta = pair[1].saturating_sub(pair[0]);
        if delta > 0 {
            deltas.push(u64::try_from(delta).unwrap_or(u64::MAX));
        }
    }
    if deltas.len() < 2 {
        return false;
    }
    deltas.sort_unstable();
    let median = deltas[deltas.len() / 2];
    let tolerance = (median / 100).max(2);
    deltas
        .iter()
        .any(|&delta| delta.abs_diff(median) > tolerance)
}

/// Distinguishes `ConformFps` from a scalar `--speed` filter without changing the
/// `VideoTemporalFilter` trait: a conform speed is `target / src` and therefore
/// depends on the measured source rate, while a scalar speed does not.
/// Resampling keeps unity speed, so no caller needs the distinction for it.
fn speed_depends_on_source_fps<T: VideoTemporalFilter>(
    temporal: &T,
    src_fps: RationalFps,
) -> Result<bool, PipelineError> {
    let probe = if (src_fps.as_f64() - 60.0).abs() < f64::EPSILON {
        RationalFps::new(30, 1)?
    } else {
        RationalFps::new(60, 1)?
    };
    Ok(
        (temporal.effective_speed(src_fps)? - temporal.effective_speed(probe)?).abs()
            > SpeedFactor::UNITY_EPSILON,
    )
}

/// Timing-only view of borrowed packets for the shared FPS estimator. That
/// estimator lives in `filter_hook` and takes an owned slice, so copy just the
/// timing fields rather than duplicating each packet's payload before workers
/// are dispatched.
fn estimate_fps_from_packet_refs(packets: &[&ContainerPacket]) -> RationalFps {
    let timing_only: Vec<ContainerPacket> = packets
        .iter()
        .map(|packet| ContainerPacket {
            track: packet.track,
            pts: packet.pts,
            dts: packet.dts,
            duration: packet.duration,
            keyframe: packet.keyframe,
            data: Vec::new(),
        })
        .collect();
    estimate_source_rational_fps(&timing_only)
}

/// Enforces one shared video clock only for files whose audio survives, and
/// rejects variable-frame-rate conform with kept audio before any worker runs.
/// With no surviving audio each encoded video track may keep its own clock.
fn check_video_clocks_for_kept_audio<T: VideoTemporalFilter>(
    media: &ContainerMedia,
    temporal: &T,
    src_fps: RationalFps,
    keeps_audio: bool,
) -> Result<(), PipelineError> {
    if !temporal.is_active() || !keeps_audio {
        return Ok(());
    }
    let mut first_speed: Option<f64> = None;
    let mut variable_frame_rate = false;
    for (index, track) in media.tracks.iter().enumerate() {
        if !track.codec.is_video() {
            continue;
        }
        let packets: Vec<&ContainerPacket> = media
            .packets
            .iter()
            .filter(|packet| packet.track == index)
            .collect();
        let decode_packets =
            select_packets_for_presentation_edit(track.presentation_edit, &packets);
        // Cadence is a property of visible frames only: a decode preroll
        // keyframe retained for inter-frame decoding would otherwise look like
        // a long first interval in an otherwise uniform track.
        let is_visible = |packet: &ContainerPacket| {
            track.presentation_edit.is_none_or(|edit| {
                packet.pts >= edit.start_us
                    && presentation_edit_end(edit).is_none_or(|end| packet.pts < end)
            })
        };
        let visible: Vec<&ContainerPacket> = decode_packets
            .iter()
            .copied()
            .filter(|packet| is_visible(packet))
            .collect();
        variable_frame_rate |= has_non_uniform_frame_durations(&visible);
        let speed = temporal.effective_speed(estimate_fps_from_packet_refs(decode_packets))?;
        match first_speed {
            Some(first) if (speed - first).abs() > SpeedFactor::UNITY_EPSILON => {
                return Err(PipelineError::TemporalFilterFailed {
                    reason: format!(
                        "video tracks resolve different playback speeds ({first} and {speed}); audio cannot follow both"
                    ),
                });
            }
            Some(_) => {}
            None => first_speed = Some(speed),
        }
    }
    if variable_frame_rate && speed_depends_on_source_fps(temporal, src_fps)? {
        return Err(PipelineError::TemporalFilterFailed {
            reason: "variable-frame-rate conform with kept audio is unsupported; pass --acodec none to drop audio".to_owned(),
        });
    }
    Ok(())
}

/// Presentation time handed to every temporal clock.
///
/// The shared file origin is the *only* origin a clock may subtract. A
/// presentation edit gates visibility and clips duration, but must never
/// rebase the clock: `--trim` compares the decoded frame against a window on
/// the file timeline, so an edit-relative PTS would select the wrong frames.
/// An inactive clock keeps the raw source PTS; its caller then applies the
/// file origin exactly once in the rebase (a no-op filter preserves the input
/// PTS verbatim).
pub(crate) fn temporal_clock_pts(
    source_pts_us: i64,
    file_origin: i64,
    temporal_active: bool,
) -> i64 {
    if temporal_active {
        source_pts_us.saturating_sub(file_origin)
    } else {
        source_pts_us
    }
}

/// Source-timeline position of a trim window's first instant.
fn trim_start_source(trim: TrimRange, file_origin: i64) -> i64 {
    i64::try_from(trim.start_us())
        .unwrap_or(i64::MAX)
        .saturating_add(file_origin)
}

/// Source PTS of the first edit-visible packet, matching the temporal clock's
/// origin.
///
/// The clock is fed file-relative source PTS, so the rebase of its dense output
/// must start from the first visible frame's absolute source position (not
/// `edit.start_us`): a leading gap (video starting after `edit.start_us`) then
/// survives instead of collapsing onto the copied/encoded audio track.
///
/// Returns `fallback` when no packet survives the edit. Uses the earliest
/// presentation time in the edit window: decoders emit frames in presentation
/// order (the H.264 reorder buffer sorts buffered pictures by PTS), so the
/// clock's first `next_frame` call carries the minimum visible PTS, not the
/// first visible packet in decode order.
fn temporal_first_visible_pts(
    edit: Option<TrackPresentation>,
    packets: &[ContainerPacket],
    fallback: i64,
) -> i64 {
    let Some(edit) = edit else {
        return fallback;
    };
    let end_us = presentation_edit_end(edit);
    packets
        .iter()
        .filter(|packet| packet.pts >= edit.start_us && end_us.is_none_or(|end| packet.pts < end))
        .map(|packet| packet.pts)
        .min()
        .unwrap_or(fallback)
}

/// Lead-in of the first visible video frame relative to the trim window.
///
/// Without a trim the clock starts at the first visible frame, so its absolute
/// source position is the lead-in that must be added back. With a trim the
/// clock already rebases kept frames onto the trim start, so the only lead-in
/// left is the distance from the trim start to the first visible frame; a
/// frame before the trim window is dropped and contributes zero.
fn temporal_video_origin(
    edit: Option<TrackPresentation>,
    packets: &[ContainerPacket],
    fallback: i64,
    trim: Option<TrimRange>,
    file_origin: i64,
) -> i64 {
    let first_visible = temporal_first_visible_pts(edit, packets, fallback);
    match trim {
        None => first_visible,
        Some(trim) => first_visible
            .saturating_sub(trim_start_source(trim, file_origin))
            .max(0),
    }
}

/// For Opus tracks decoded from MP4 with an `elst` priming edit, the decoder
/// already strips `OpusHead.pre_skip` samples from the PCM output, so the
/// decoded stream begins after `pre_skip` rather than at the raw priming packet.
fn audio_decoded_origin(source_track: &ContainerTrack, track_origin: i64) -> i64 {
    if source_track.codec == VideoCodec::Opus
        && source_track.presentation_edit.is_some()
        && source_track.config.len() >= 12
        && &source_track.config[..8] == b"OpusHead"
    {
        let pre_skip = u16::from_le_bytes([source_track.config[10], source_track.config[11]]);
        if pre_skip > 0 {
            let pre_skip_us = rescale_ticks(i64::from(pre_skip), 1, OPUS_RATE);
            return track_origin.saturating_add(pre_skip_us);
        }
    }
    track_origin
}

/// First edit-visible start of an audio track on the file-level timeline.
///
/// A presentation edit shifts the first audible sample past its decoded origin;
/// both the minimum-origin calculation and the audio worker must use the same
/// value or the speed-scaled rebase and the measured lead-in disagree.
pub(crate) fn audio_visible_start(track: &ContainerTrack, track_origin: i64) -> i64 {
    let decoded_origin = audio_decoded_origin(track, track_origin);
    track
        .presentation_edit
        .map_or(decoded_origin, |edit| edit.start_us.max(decoded_origin))
}

/// File-relative timestamp of the first decoded sample that survives a
/// presentation edit.
///
/// The sample grid is anchored at the decoded origin: a sub-sample edit start
/// (10 µs at 48 kHz) hides the sample at 0 while the first audible one lands at
/// 20 µs. The output lead-in must describe that sample, not the edit boundary,
/// or a trim window starting before the edit shifts the kept audio.
fn audio_first_visible_sample_pts(
    track: &ContainerTrack,
    track_origin: i64,
    timeline_origin: i64,
) -> i64 {
    let decoded_origin = audio_decoded_origin(track, track_origin);
    let Some(edit) = track.presentation_edit else {
        return decoded_origin.saturating_sub(timeline_origin);
    };
    let edit_start = edit.start_us;
    let elapsed = edit_start.saturating_sub(decoded_origin).max(0);
    let Some(rate) = track.sample_rate.filter(|&rate| rate > 0) else {
        return decoded_origin
            .saturating_add(elapsed)
            .saturating_sub(timeline_origin);
    };
    // Same floor(index * 1_000_000 / rate) grid the edit filter uses: the
    // smallest index whose timestamp reaches `edit_start`.
    let elapsed = u128::try_from(elapsed).unwrap_or(u128::MAX);
    let first_index = elapsed
        .saturating_mul(u128::from(rate))
        .saturating_add(999_999)
        / 1_000_000;
    let offset = first_index.saturating_mul(1_000_000) / u128::from(rate);
    decoded_origin
        .saturating_add(i64::try_from(offset).unwrap_or(i64::MAX))
        .saturating_sub(timeline_origin)
}

/// Offset the audio encoder's zero-based packets must carry after a trim.
///
/// The encoder always starts its PCM at zero, so a track whose first retained
/// sample lies after the trim start would otherwise play that much too early.
/// The lead-in is measured on the file timeline (the same timeline the trim
/// selects on) and scaled by playback speed exactly like the video clock.
fn audio_trim_lead_in(first_audible_file_relative: i64, trim: TrimRange, speed: f64) -> i64 {
    let lead_in = first_audible_file_relative
        .saturating_sub(i64::try_from(trim.start_us()).unwrap_or(i64::MAX))
        .max(0);
    speed_scaled_shift(lead_in, 0, speed)
}

/// The packet-copy path shared by video, audio and timed-text tracks.
#[allow(
    clippy::too_many_arguments,
    reason = "copy planning, staging, the observer's progress sink and the shared packet counter stay explicit per track"
)]
fn copy_track<O: ExecutionObserver>(
    source_track: &ContainerTrack,
    track_packets: Vec<ContainerPacket>,
    new_index: usize,
    rebase: Option<i64>,
    target: &Path,
    tracks: &mut [Option<ContainerTrack>],
    packets: &mut Vec<ContainerPacket>,
    progress: Option<&ThrottledProgress<'_, O>>,
    work_done: &AtomicU64,
) -> Result<(), PipelineError> {
    // Compatibility was already checked in `transcode_file` before any worker
    // started; do not validate the same codec/format pair twice here.
    let slot = tracks
        .get_mut(new_index)
        .ok_or_else(|| PipelineError::RemuxFailed {
            path: target.to_path_buf(),
            reason: format!("track index {new_index} is out of range"),
        })?;
    let mut copied_track = source_track.clone();
    let mut copied = track_packets;
    for packet in &mut copied {
        packet.track = new_index;
        if let Some(progress) = progress {
            // One file-wide counter: copied packets and decoded/encoded frames
            // must advance the same progress bar, not restart per track.
            let done = work_done.fetch_add(1, Ordering::Relaxed).saturating_add(1);
            progress.update_before_commit(done);
        }
    }
    if let Some(origin) = rebase {
        rebase_source_packets(&mut copied, origin);
        copied_track.presentation_edit = copied_track
            .presentation_edit
            .map(|edit| edit.shifted(origin.saturating_neg()));
    }
    *slot = Some(copied_track);
    packets.extend(copied);
    Ok(())
}

/// Internal short-circuit used when the audio worker has already failed: the
/// video side must stop instead of encoding the rest of a long clip. The real
/// worker error is recovered when the thread is joined.
const AUDIO_ABORT_REASON: &str = "audio worker aborted";

fn audio_abort_error() -> PipelineError {
    PipelineError::RemuxFailed {
        path: PathBuf::new(),
        reason: AUDIO_ABORT_REASON.to_owned(),
    }
}

struct AudioEncodeJob {
    source_track: ContainerTrack,
    track_packets: Vec<ContainerPacket>,
    codec: TargetAudioCodec,
    config: AudioEncodeConfig,
    new_index: usize,
    track_origin: i64,
}

struct ExternalAudioJob {
    track: ExternalAudioTrack,
    new_index: usize,
}

/// One audio worker queue entry: either a source track being re-encoded or the
/// validated external file appended/replacing source audio.
enum AudioJob {
    Source(AudioEncodeJob),
    External(ExternalAudioJob),
}

struct VideoEncodeJob {
    source_track: ContainerTrack,
    track_packets: Vec<ContainerPacket>,
    mode: VideoEncodeMode,
    decode_mode: VideoDecodeMode,
    new_index: usize,
    track_origin: i64,
}

fn apply_audio_event(
    event: AudioWorkerEvent,
    tracks: &mut [Option<ContainerTrack>],
    packets: &mut Vec<ContainerPacket>,
) {
    match event {
        AudioWorkerEvent::TrackHeader { new_index, track } => {
            if let Some(slot) = tracks.get_mut(new_index) {
                *slot = Some(track);
            }
        }
        AudioWorkerEvent::PacketBatch(batch) => packets.extend(batch),
    }
}

/// Drains everything the audio worker has queued so far without ever blocking
/// the video encoder. A failed worker short-circuits video immediately.
fn drain_audio_nonblocking(
    audio_rx: Option<&mpsc::Receiver<AudioWorkerEvent>>,
    audio_failed: &AtomicBool,
    tracks: &mut [Option<ContainerTrack>],
    packets: &mut Vec<ContainerPacket>,
) -> Result<(), PipelineError> {
    let Some(rx) = audio_rx else {
        return Ok(());
    };
    while let Ok(event) = rx.try_recv() {
        apply_audio_event(event, tracks, packets);
    }
    if audio_failed.load(Ordering::Acquire) {
        return Err(audio_abort_error());
    }
    Ok(())
}

fn presentation_edit_end(edit: TrackPresentation) -> Option<i64> {
    edit.duration_us.map(|duration| {
        edit.start_us
            .saturating_add(i64::try_from(duration).unwrap_or(i64::MAX))
    })
}

/// Selects the decode-ordered packet span needed to decode every visible frame
/// in `edit`, including preceding reference frames back to the governing
/// keyframe so inter-frame decoders (H.264/HEVC/AV1/VP9) never start mid-GOP.
pub(crate) fn select_packets_for_presentation_edit<P>(
    edit: Option<TrackPresentation>,
    packets: &[P],
) -> &[P]
where
    P: Borrow<ContainerPacket>,
{
    let Some(edit) = edit else {
        return packets;
    };
    let end_us = presentation_edit_end(edit);
    let is_visible = |packet: &P| {
        let packet = borrowed_packet(packet);
        packet.pts >= edit.start_us && end_us.is_none_or(|end| packet.pts < end)
    };
    let Some(first_visible) = packets.iter().position(is_visible) else {
        return &[];
    };
    let last_visible = packets
        .iter()
        .rposition(is_visible)
        .unwrap_or(first_visible);
    let mut decode_start = packets[..=first_visible]
        .iter()
        .rposition(|packet| borrowed_packet(packet).keyframe)
        .unwrap_or(0);
    // Open GOP: if a later B-frame in the visible window displays earlier than
    // the chosen keyframe, back up to the preceding keyframe too.
    if let Some(min_visible_pts) = packets[first_visible..=last_visible]
        .iter()
        .filter(|packet| is_visible(packet))
        .map(|packet| borrowed_packet(packet).pts)
        .min()
    {
        while decode_start > 0 && borrowed_packet(&packets[decode_start]).pts > min_visible_pts {
            decode_start = packets[..decode_start]
                .iter()
                .rposition(|packet| borrowed_packet(packet).keyframe)
                .unwrap_or(0);
        }
    }
    &packets[decode_start..=last_visible]
}

/// Trims one decoded frame time to `edit`'s visible interval and rebases PTS
/// to that interval's start. Shared by every temporal backend so a hidden
/// pre-edit reference frame can never reach the temporal clock.
pub(crate) fn presentation_edit_frame_time(
    edit: Option<TrackPresentation>,
    pts_us: i64,
    duration: u64,
) -> Option<(i64, u64)> {
    let Some(edit) = edit else {
        return Some((pts_us, duration));
    };
    let end_us = presentation_edit_end(edit);
    if pts_us < edit.start_us || end_us.is_some_and(|end| pts_us >= end) {
        return None;
    }
    let mut duration_us = duration;
    if let Some(end) = end_us {
        let frame_end = pts_us.saturating_add(i64::try_from(duration_us).unwrap_or(i64::MAX));
        if frame_end > end {
            duration_us = u64::try_from(end.saturating_sub(pts_us)).unwrap_or(0);
        }
    }
    Some((pts_us.saturating_sub(edit.start_us), duration_us))
}

/// Filters one decoded frame against `edit`, clips its duration to a bounded
/// edit end, and rebases PTS to the edit interval start.
fn apply_frame_presentation_edit(
    edit: Option<TrackPresentation>,
    info: DecodedFrameInfo,
) -> Option<DecodedFrameInfo> {
    let (pts_us, duration_us) = presentation_edit_frame_time(edit, info.pts_us, info.duration_us)?;
    Some(DecodedFrameInfo {
        pts_us,
        duration_us,
        ..info
    })
}

/// Encodes an animation container directly from decoded frames: audio is
/// dropped and the video frames bypass 4:2:0 entirely for animation sources.
// Every source container is dispatched in one place so loop/alpha metadata is
// carried unchanged from the probe into the animation encoder.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "source-container dispatch, shared file timeline and frame staging share one decode pass"
)]
fn transcode_to_animation<F: SpatialFilter, T: VideoTemporalFilter, O: ExecutionObserver>(
    item: &VideoTranscodeItem,
    tag: usize,
    frame_workers: usize,
    decoded_video: &mut Vec<VideoDecodeMode>,
    filter: &F,
    temporal: &T,
    media: &ContainerMedia,
    timeline_origin: i64,
    observer: &O,
    budget: &fastconv_domain::ResourceBudget,
    memory_cap: u64,
    anim_worker_cap: usize,
    progress: Option<&ThrottledProgress<'_, O>>,
) -> Result<(u64, u64, u64, Option<String>), PipelineError> {
    let source = item.source();
    let target = item.target();
    let format = item.output_format();
    let VideoTrackAction::Encode(mode) = item.video_action() else {
        return Err(encode_error(
            source,
            "animation output requires video re-encoding",
        ));
    };
    if !matches!(
        mode,
        VideoEncodeMode::CpuGif { .. }
            | VideoEncodeMode::CpuWebp { .. }
            | VideoEncodeMode::CpuApng { .. }
            | VideoEncodeMode::CpuJxl { .. }
            | VideoEncodeMode::CpuAvif { .. }
            | VideoEncodeMode::CpuHeic { .. }
    ) {
        return Err(encode_error(
            source,
            "animation output only supports CPU animation encoding",
        ));
    }
    let quality = mode.quality();
    let video_index = media
        .tracks
        .iter()
        .position(|track| track.codec.is_video())
        .ok_or_else(|| decode_error(source, "source has no video track to encode"))?;
    let track = &media.tracks[video_index];
    // A tighter budget must cap the animation working set even though the
    // animation encoder has no worker-owned pool of its own.
    let frame_bytes = u64::from(track.width.unwrap_or(0))
        .saturating_mul(u64::from(track.height.unwrap_or(0)))
        .saturating_mul(4);
    if frame_bytes > memory_cap {
        return Err(decode_error(
            source,
            format!(
                "animation frame needs {frame_bytes} bytes, exceeding the {memory_cap}-byte budget"
            ),
        ));
    }
    let mut packets: Vec<ContainerPacket> = media
        .packets
        .iter()
        .filter(|packet| packet.track == video_index)
        .cloned()
        .collect();
    packets.sort_by_key(|packet| (packet.dts, packet.pts));
    let decode_packets = select_packets_for_presentation_edit(track.presentation_edit, &packets);

    // Loop count and alpha support were validated at the probe boundary;
    // plain video sources keep infinite playback and opaque pixels. An
    // explicit per-item override (from --loop) wins over source metadata.
    let animation: AnimationMeta = item
        .streams()
        .iter()
        .find_map(fastconv_domain::VideoStreamInfo::animation)
        .unwrap_or_default();
    let loop_count = item.loop_count().unwrap_or(animation.loop_count());

    let staging = StagingTarget::create_with_handle(target, tag)?;
    // An inactive temporal filter must not rewrite the source's presentation
    // timing: pass `None` so the animation sink keeps `info.pts_us`/duration,
    // and skip the rate estimate's duration allocation/sort entirely.
    let temporal_active = temporal.is_active();
    let src_fps = if temporal_active {
        estimate_source_rational_fps(decode_packets)
    } else {
        RationalFps::new(30, 1)?
    };
    let mut temporal_state = temporal.new_state_for_fps(src_fps)?;
    let emitted_frames = std::cell::Cell::new(0_u64);
    let mut consumed_frames = 0_u64;
    let mut next_emission =
        |source_pts_us: i64, duration_us: u64| -> Result<Option<TemporalEmission>, PipelineError> {
            if observer.is_cancelled() {
                return Err(PipelineError::Cancelled);
            }
            // Every decoded source frame advances file progress, whether or
            // not the temporal filter emits one. This also covers the no-op
            // temporal filter used by plain animation conversions, and keeps
            // the count in the same (source-frame) units as the file total.
            if let Some(progress) = progress {
                consumed_frames = consumed_frames.saturating_add(1);
                progress.update_before_commit(consumed_frames);
            }
            if temporal_active {
                // `--trim` compares against the shared file timeline, so feed
                // the clock the raw source PTS minus that one file origin.
                let timeline_pts_us = temporal_clock_pts(source_pts_us, timeline_origin, true);
                let emission =
                    temporal.next_frame(&mut temporal_state, timeline_pts_us, duration_us)?;
                if !emission.is_dropped() {
                    emitted_frames.set(
                        emitted_frames
                            .get()
                            .saturating_add(u64::from(emission.count())),
                    );
                }
                Ok(Some(emission))
            } else {
                Ok(None)
            }
        };
    let animation_workers = frame_workers.min(anim_worker_cap).max(1);
    let written = video_anim::encode_animation_stream_with_filters(
        format,
        quality,
        animation_workers,
        loop_count,
        staging.file()?,
        filter,
        budget,
        observer,
        |sink| match item.input_format() {
            VideoContainerFormat::Gif => {
                video_anim::decode_gif_frames_streaming_pixels(source, |info, rgb| {
                    let emission = next_emission(info.pts_us, info.duration_us)?;
                    sink(info, rgb, emission)
                })
            }
            VideoContainerFormat::Webp => {
                video_anim::decode_webp_frames_streaming_pixels(source, |info, rgb| {
                    let emission = next_emission(info.pts_us, info.duration_us)?;
                    sink(info, rgb, emission)
                })
            }
            VideoContainerFormat::Apng => {
                video_anim::decode_apng_frames_streaming_pixels(source, |info, rgb| {
                    let emission = next_emission(info.pts_us, info.duration_us)?;
                    sink(info, rgb, emission)
                })
            }
            #[cfg(feature = "img-jxl")]
            VideoContainerFormat::Jxl => {
                video_anim::decode_jxl_frames_streaming_pixels(source, |info, rgb| {
                    let emission = next_emission(info.pts_us, info.duration_us)?;
                    sink(info, rgb, emission)
                })
            }
            #[cfg(feature = "img-avif-dec")]
            VideoContainerFormat::Avif => {
                crate::avif_anim::decode_avif_frames_streaming_pixels(source, |info, rgb| {
                    let emission = next_emission(info.pts_us, info.duration_us)?;
                    sink(info, rgb, emission)
                })
            }
            #[cfg(feature = "img-heic-dec")]
            VideoContainerFormat::Heic => {
                crate::heic_anim::decode_heic_frames_streaming_pixels(source, |info, rgb| {
                    let emission = next_emission(info.pts_us, info.duration_us)?;
                    sink(info, rgb, emission)
                })
            }
            #[cfg(not(feature = "img-jxl"))]
            VideoContainerFormat::Jxl => Err(PipelineError::feature_disabled(
                source,
                "JPEG XL transcode",
                "img-jxl",
            )),
            #[cfg(not(feature = "img-avif-dec"))]
            VideoContainerFormat::Avif => Err(PipelineError::feature_disabled(
                source,
                "AVIF transcode",
                "img-avif-dec",
            )),
            #[cfg(not(feature = "img-heic-dec"))]
            VideoContainerFormat::Heic => Err(PipelineError::feature_disabled(
                source,
                "HEIC transcode",
                "img-heic-dec",
            )),
            _ => decode_video_track_streaming_with_cancel(
                source,
                track,
                decode_packets,
                |info, pack| {
                    // The edit only gates visibility and clips duration; the clock
                    // must see the raw source PTS minus the file origin (see
                    // `temporal_clock_pts`), never the edit-relative timestamp.
                    let source_pts_us = info.pts_us;
                    let Some(info) = apply_frame_presentation_edit(track.presentation_edit, info)
                    else {
                        return Ok(());
                    };
                    // Decide before converting NV12 to RGB: a dropped frame never
                    // pays for the pixel round trip or the spatial filter.
                    let emission = next_emission(source_pts_us, info.duration_us)?;
                    if emission.is_some_and(TemporalEmission::is_dropped) {
                        return Ok(());
                    }
                    let pitch = usize::try_from(info.width)
                        .map_err(|_| decode_error(source, "video frame width overflows usize"))?;
                    let length = nv12_buffer_len(info.width, info.height, pitch)?;
                    // Both the NV12 staging buffer and the RGB conversion output
                    // are live at once; admit them before either allocation.
                    let rgb_len = u64::from(info.width)
                        .saturating_mul(u64::from(info.height))
                        .saturating_mul(3);
                    enforce_decoded_budget(
                        source,
                        u64::try_from(length)
                            .unwrap_or(u64::MAX)
                            .saturating_add(rgb_len),
                    )?;
                    let mut nv12 = vec![0_u8; length];
                    pack(&mut nv12, pitch)?;
                    let rgb = video_anim::nv12_to_rgb8(
                        &nv12,
                        pitch,
                        info.width,
                        info.height,
                        info.color,
                    )?;
                    sink(
                        AnimFrameInfo {
                            width: info.width,
                            height: info.height,
                            pts_us: info.pts_us,
                            duration_us: info.duration_us,
                            channels: 3,
                        },
                        &rgb,
                        emission,
                    )
                },
                // The observer already gates frame delivery; also let the
                // decoder honour cancellation while it polls for output.
                &|| observer.is_cancelled(),
            ),
        },
    )?;
    if emitted_frames.get() == 0
        && let Some(trim) = temporal.trim()
    {
        return Err(PipelineError::TemporalFilterFailed {
            reason: format!("trim {trim} selects no animation frames from this source"),
        });
    }
    staging.commit_if(observer)?;
    // Animation output decodes frames even though it has no video encode job.
    decoded_video.push(item.decode_mode());
    Ok((written, input_size(source), input_size(target), None))
}

/// Returns whether `track` will remain in the muxed output (excluding source
/// audio dropped by `--no-audio` or `--replace-audio`).
fn track_survives(track: &ContainerTrack, item: &VideoTranscodeItem) -> bool {
    !track.codec.is_audio() || !matches!(item.audio_action(), AudioTrackAction::Drop)
}

/// Selects the shared file-level origin across only the source tracks that
/// survive into the output.
///
/// An added external audio track starts at presentation time zero, so when one
/// is present the shared origin must be the earliest *visible* presentation
/// start among surviving source tracks using the muxers' canonical
/// [`visible_track_starts`] rule:
/// - dropped source audio (`--replace-audio`) is excluded so it cannot pull
///   replacement audio ahead of the first visible video frame, while retained
///   source audio (`--add-audio`) stays eligible to preserve its lead;
/// - B-frame decode lead (`first_dts < earliest_pts`), edit-list preroll
///   (`pts < edit.start_us`), and edits starting below `min(first_dts,
///   earliest_pts)` all match what the MP4/MOV and Matroska/WebM muxers treat
///   as each track's visible start.
///
/// Without external audio the established decode-origin rule is kept.
fn file_timeline_origin(
    media: &ContainerMedia,
    item: &VideoTranscodeItem,
    has_external_audio: bool,
) -> i64 {
    if has_external_audio {
        visible_track_starts(media)
            .into_iter()
            .enumerate()
            .filter_map(|(index, start)| {
                let track = media.tracks.get(index)?;
                track_survives(track, item).then_some(start)?
            })
            .min()
            .unwrap_or(0)
    } else {
        media
            .packets
            .iter()
            .filter(|packet| {
                media
                    .tracks
                    .get(packet.track)
                    .is_some_and(|track| track_survives(track, item))
            })
            .map(|packet| packet.dts)
            .min()
            .unwrap_or(0)
    }
}

/// Applies an active spatial filter to every decoded YUV420 frame, preserving
/// colour and timing. One reusable destination is shared by the whole stream.
/// Sum of one frame's three planar YUV420 buffers.
#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
#[cfg(test)]
fn frame_yuv_bytes(frame: &Yuv420Frame) -> u64 {
    u64::try_from(frame.y.len())
        .unwrap_or(u64::MAX)
        .saturating_add(u64::try_from(frame.u.len()).unwrap_or(u64::MAX))
        .saturating_add(u64::try_from(frame.v.len()).unwrap_or(u64::MAX))
}

/// Resizes one decoded frame in place with a caller-owned reusable destination.
/// Used by the streaming temporal path, where the source frame is cloned only
/// after the temporal decision has kept it.
#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
#[cfg(test)]
fn scale_single_yuv420_frame<F: SpatialFilter>(
    source: &Path,
    frame: &mut Yuv420Frame,
    filter: &F,
    state: &mut F::State,
    destination: &mut Yuv420Destination,
    retained_bytes: u64,
    workspace_bytes: u64,
) -> Result<(), PipelineError> {
    let (width, height) = filter.target_dimensions(frame.width, frame.height)?;
    let growth = estimated_plane_bytes(width, height, 1);
    // Charge the whole live set before any destination plane can grow: frames
    // already retained, this frame, the streaming decoder's NV12 + planar
    // scratch, the reusable destination, the resolved destination growth and
    // the filter's private scratch.
    let live = retained_bytes
        .saturating_add(frame_yuv_bytes(frame))
        .saturating_add(streaming_source_working_bytes(frame.width, frame.height))
        .saturating_add(frame_yuv_bytes_destination(destination))
        .saturating_add(growth)
        .saturating_add(workspace_bytes);
    enforce_decoded_budget(source, live)?;
    filter.filter_yuv420(
        state,
        destination,
        Yuv420Source {
            y: &frame.y,
            u: &frame.u,
            v: &frame.v,
            width: frame.width,
            height: frame.height,
            color: frame.color,
        },
    )?;
    std::mem::swap(&mut destination.y, &mut frame.y);
    std::mem::swap(&mut destination.u, &mut frame.u);
    std::mem::swap(&mut destination.v, &mut frame.v);
    std::mem::swap(&mut destination.width, &mut frame.width);
    std::mem::swap(&mut destination.height, &mut frame.height);
    Ok(())
}

/// Resizes every decoded frame in place. The complete live set is admitted
/// before each resize: frames already resized, source frames still resident
/// (including those not yet resized), the destination's retained capacity, and
/// the destination's resolved growth. Charging only the current source and the
/// destination's pre-resize size lets a near-limit upscale exceed the
/// per-track budget while the final resize is in flight.
#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
#[cfg(test)]
fn scale_yuv420_frames<F: SpatialFilter>(
    source: &Path,
    frames: &mut [Yuv420Frame],
    filter: &F,
    state: &mut F::State,
) -> Result<(), PipelineError> {
    let mut destination = Yuv420Destination::default();
    let mut resized_bytes: u64 = 0;
    let mut resident_source_bytes = frames.iter().fold(0_u64, |total, frame| {
        total.saturating_add(frame_yuv_bytes(frame))
    });
    for frame in frames.iter_mut() {
        let source_bytes = frame_yuv_bytes(frame);
        resident_source_bytes = resident_source_bytes.saturating_sub(source_bytes);
        let (dst_width, dst_height) = filter.target_dimensions(frame.width, frame.height)?;
        let destination_growth = estimated_plane_bytes(dst_width, dst_height, 1);
        let live = resized_bytes
            .saturating_add(resident_source_bytes)
            .saturating_add(source_bytes)
            .saturating_add(frame_yuv_bytes_destination(&destination))
            .saturating_add(destination_growth);
        enforce_decoded_budget(source, live)?;
        filter.filter_yuv420(
            state,
            &mut destination,
            Yuv420Source {
                y: &frame.y,
                u: &frame.u,
                v: &frame.v,
                width: frame.width,
                height: frame.height,
                color: frame.color,
            },
        )?;
        // Swap the filtered planes into this frame and reuse its previous
        // source buffers as the next frame's destination scratch, so the
        // whole stream never reallocates a plane after the first frame.
        std::mem::swap(&mut destination.y, &mut frame.y);
        std::mem::swap(&mut destination.u, &mut frame.u);
        std::mem::swap(&mut destination.v, &mut frame.v);
        std::mem::swap(&mut destination.width, &mut frame.width);
        std::mem::swap(&mut destination.height, &mut frame.height);
        resized_bytes = resized_bytes.saturating_add(frame_yuv_bytes(frame));
    }
    Ok(())
}

/// Retained capacity of the reusable destination's planes, not their current
/// lengths: a resize to a smaller target leaves the larger allocation live.
/// Zero until the first resize has run.
fn frame_yuv_bytes_destination(dst: &Yuv420Destination) -> u64 {
    u64::try_from(dst.y.capacity())
        .unwrap_or(u64::MAX)
        .saturating_add(u64::try_from(dst.u.capacity()).unwrap_or(u64::MAX))
        .saturating_add(u64::try_from(dst.v.capacity()).unwrap_or(u64::MAX))
}

/// Decodes a track while the temporal filter decides per frame, so dropped
/// frames never become owned pixel buffers and are never resized. Every retained
/// frame is charged against the single per-track decoded budget.
#[cfg(test)]
#[allow(
    clippy::too_many_lines,
    reason = "edit trimming, streaming memory budgeting and per-emission admission share one decode loop"
)]
#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
fn decode_temporal_frames<F: SpatialFilter, T: VideoTemporalFilter>(
    source: &Path,
    track: &ContainerTrack,
    packets: &[ContainerPacket],
    filter: &F,
    temporal: &T,
    budget: &fastconv_domain::ResourceBudget,
    timeline_origin: i64,
) -> Result<Vec<Yuv420Frame>, PipelineError> {
    // Decode the visible span only, but keep pre-edit reference packets so
    // inter-frame codecs never start mid-GOP. Every decoded frame is trimmed
    // against the edit *before* it reaches the temporal clock, otherwise a
    // speed change would expose pictures hidden by the source edit.
    let decode_packets = select_packets_for_presentation_edit(track.presentation_edit, packets);
    let src_fps = estimate_source_rational_fps(decode_packets);
    let src_width = u32::from(track.width.unwrap_or(0));
    let src_height = u32::from(track.height.unwrap_or(0));
    let (dst_width, dst_height) = if filter.is_active() {
        filter.target_dimensions(src_width, src_height)?
    } else {
        (src_width, src_height)
    };
    // Preflight the estimated post-temporal frame count: a speed-up keeps
    // fewer frames, a slow-down duplicates them, and both must fit the budget.
    let input_frames = u128::try_from(decode_packets.len()).unwrap_or(u128::MAX);
    let out_fps = temporal.output_fps(src_fps)?;
    let effective_speed = temporal.effective_speed(src_fps)?;
    if !effective_speed.is_finite() || effective_speed <= 0.0 {
        return Err(PipelineError::TemporalFilterFailed {
            reason: format!("temporal speed must be finite and positive, got {effective_speed}"),
        });
    }
    // ceil(input_frames * out_fps / (src_fps * effective_speed)): a slow-down
    // doubles the preflight budget at 0.5x, a speed-up halves it at 2x. The
    // f64 estimate is rounded up and clamped; exact live bytes are rechecked
    // below for every emitted frame.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "preflight estimate is rounded up and clamped; exact byte checks run per frame"
    )]
    let estimated = {
        let source_rate = f64::from(src_fps.numerator()) / f64::from(src_fps.denominator());
        let target_rate = f64::from(out_fps.numerator()) / f64::from(out_fps.denominator());
        let frames = (input_frames as f64) * target_rate / (source_rate * effective_speed);
        if frames >= usize::MAX as f64 {
            usize::MAX
        } else {
            frames.ceil() as usize
        }
    };
    // The streaming decoder reuses one NV12 buffer and one planar frame for
    // every source packet; only those live buffers, not the whole source
    // duration, belong in the budget.
    let source_working_bytes = streaming_source_working_bytes(src_width, src_height);
    enforce_decoded_budget(source, source_working_bytes)?;
    let workspace_bytes = filter.workspace_bytes(src_width, src_height, dst_width, dst_height);
    if filter.is_active() && workspace_bytes > budget.max_scratch_bytes().get() {
        return Err(PipelineError::SpatialFilterFailed {
            reason: format!(
                "spatial filter needs {workspace_bytes} scratch bytes, exceeding the {}-byte budget",
                budget.max_scratch_bytes().get()
            ),
        });
    }
    let estimated_target = estimated_plane_bytes(dst_width, dst_height, estimated)
        .saturating_add(source_working_bytes)
        .saturating_add(workspace_bytes);
    enforce_decoded_budget(source, estimated_target)?;

    let mut temporal_state = temporal.new_state_for_fps(src_fps)?;
    let mut filter_state = filter.new_state_with_max_bytes(budget.max_scratch_bytes_usize());
    let mut destination = Yuv420Destination::default();
    let mut frames = Vec::new();
    let mut retained_bytes = 0_u64;
    decode_video_track_yuv420_streaming(
        source,
        track,
        decode_packets,
        MAX_DECODED_BYTES_PER_TRACK,
        |decoded| {
            let Some((_, duration_us)) = presentation_edit_frame_time(
                track.presentation_edit,
                decoded.pts_us,
                decoded.duration_us,
            ) else {
                return Ok(());
            };
            // `--trim` addresses the shared file timeline: the edit only hid this
            // frame and clipped its duration, it must not rebase the clock. Both
            // video and audio therefore compare raw source PTS minus the one file
            // origin against the same trim window.
            let timeline_pts_us = temporal_clock_pts(decoded.pts_us, timeline_origin, true);
            let emission =
                temporal.next_frame(&mut temporal_state, timeline_pts_us, duration_us)?;
            if emission.is_dropped() {
                return Ok(());
            }
            // The decoder's NV12 + planar scratch, the retained frames and the
            // clone about to be made stay live together; admit all of them before
            // any plane is cloned or resized.
            let incoming_bytes = frame_yuv_bytes(decoded).max(source_working_bytes);
            let preclone = retained_bytes
                .saturating_add(incoming_bytes)
                .saturating_add(frame_yuv_bytes(decoded))
                .saturating_add(frame_yuv_bytes_destination(&destination))
                .saturating_add(workspace_bytes);
            enforce_decoded_budget(source, preclone)?;
            let mut kept = clone_yuv420_frame(decoded);
            if filter.is_active() {
                scale_single_yuv420_frame(
                    source,
                    &mut kept,
                    filter,
                    &mut filter_state,
                    &mut destination,
                    retained_bytes,
                    workspace_bytes,
                )?;
            }
            if !kept.width.is_multiple_of(2) || !kept.height.is_multiple_of(2) {
                return Err(encode_error(
                    source,
                    format!(
                        "spatial filter produced odd 4:2:0 dimensions {}x{}",
                        kept.width, kept.height
                    ),
                ));
            }
            // Admit all duplicated copies at once: retained frames, the `kept`
            // frame still alive during the final clone, the decoder's NV12 and
            // planar scratch, the reusable destination and filter scratch all
            // share the one cap.
            let kept_bytes = frame_yuv_bytes(&kept);
            let projected = retained_bytes
                .saturating_add(
                    kept_bytes.saturating_mul(u64::from(emission.count()).saturating_add(1)),
                )
                .saturating_add(source_working_bytes)
                .saturating_add(frame_yuv_bytes_destination(&destination))
                .saturating_add(workspace_bytes);
            enforce_decoded_budget(source, projected)?;
            for offset in 0..emission.count() {
                let timing = emission.timing(offset);
                kept.pts_us = timing.pts_us;
                kept.duration_us = timing.duration_us;
                frames.push(clone_yuv420_frame(&kept));
            }
            // Running total: rescanning every previously retained frame here would
            // turn a long clip into O(n^2) work.
            retained_bytes = retained_bytes
                .saturating_add(kept_bytes.saturating_mul(u64::from(emission.count())));
            Ok(())
        },
    )?;
    if frames.is_empty()
        && let Some(trim) = temporal.trim()
    {
        return Err(decode_error(
            source,
            format!("trim {trim} selects no video frames from this track"),
        ));
    }
    Ok(frames)
}

// Track-by-track dispatch keeps copy/encode decisions explicit per codec.
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "per-file dispatch needs both filters, the observer and both budget-derived limits together"
)]
fn transcode_file<
    F: SpatialFilter,
    T: VideoTemporalFilter,
    A: AudioPcmFilter,
    O: ExecutionObserver,
>(
    item: &VideoTranscodeItem,
    tag: usize,
    frame_workers: usize,
    decoded_video: &mut Vec<VideoDecodeMode>,
    filter: &F,
    temporal: &T,
    audio_filter: &A,
    observer: &O,
    budget: &fastconv_domain::ResourceBudget,
    memory_cap: u64,
    worker_cap: Option<usize>,
    anim_worker_cap: usize,
    intra_reporter: Option<&ProgressReporter<'_, O>>,
    intra_active: &AtomicBool,
) -> Result<(u64, u64, u64, Option<String>), PipelineError> {
    if observer.is_cancelled() {
        return Err(PipelineError::Cancelled);
    }
    let source = item.source();
    let target = item.target();
    let format = item.output_format();
    let media = demux_video(source, item.input_format())?;
    // Single-file batches with an active observer get frame/packet-level
    // progress; multi-item batches keep item-level reporting only. Animation
    // progress counts consumed source frames, so its source-packet total stays
    // valid under a temporal filter. Other backends count output frames, whose
    // number retiming can change — leave their total unknown in that case.
    // All of this is skipped for an inactive observer to keep CLI/bench paths
    // free of extra work.
    let animation_target = matches!(
        format,
        VideoContainerFormat::Gif
            | VideoContainerFormat::Webp
            | VideoContainerFormat::Apng
            | VideoContainerFormat::Jxl
            | VideoContainerFormat::Avif
            | VideoContainerFormat::Heic
    );
    let intra_total: Option<u64> = if intra_reporter.is_none() {
        // No listener: nothing to report.
        None
    } else if animation_target {
        // Animation progress counts consumed source frames, so its source
        // packet total stays valid under a temporal filter. A presentation
        // edit hides source frames the animation callback never counts; a
        // packet-derived total would then stall below the real count until
        // the final report, so leave it unknown.
        media
            .tracks
            .iter()
            .position(|track| track.codec.is_video())
            .filter(|&index| media.tracks[index].presentation_edit.is_none())
            .and_then(|index| {
                media
                    .packets
                    .iter()
                    .filter(|packet| packet.track == index)
                    .count()
                    .try_into()
                    .ok()
            })
    } else if temporal.is_active() {
        // Retiming changes the output frame count: the packet total is no
        // longer an honest denominator. Report live units with no total
        // instead of going silent.
        None
    } else {
        // Only packets that actually produce work: a dropped audio track is
        // never decoded, copied or encoded.
        Some(
            u64::try_from(
                media
                    .packets
                    .iter()
                    .filter(|packet| {
                        media.tracks.get(packet.track).is_none_or(|track| {
                            !track.codec.is_audio() || item.audio_action() != AudioTrackAction::Drop
                        })
                    })
                    .count(),
            )
            .unwrap_or(u64::MAX),
        )
    };
    let intra_storage = intra_reporter
        .map(|reporter| ThrottledProgress::for_total(reporter, intra_total, VIDEO_UNKNOWN_STRIDE));
    let intra_progress = intra_storage.as_ref();
    // One file-level origin for every track: a temporal clock must see the
    // same file-relative position on the animation path as on the video path.
    let has_external_audio = item.external_audio().is_some();
    let origin = file_timeline_origin(&media, item, has_external_audio);
    if animation_target {
        let result = transcode_to_animation(
            item,
            tag,
            frame_workers,
            decoded_video,
            filter,
            temporal,
            &media,
            origin,
            observer,
            budget,
            memory_cap,
            anim_worker_cap,
            intra_progress,
        );
        if result.is_ok()
            && let Some(progress) = intra_storage.as_ref()
        {
            intra_active.store(progress.finish(), Ordering::Relaxed);
        }
        return result;
    }
    let src_fps = if temporal.is_active() {
        match media.tracks.iter().position(|track| track.codec.is_video()) {
            Some(video_index) => {
                let packets: Vec<ContainerPacket> = media
                    .packets
                    .iter()
                    .filter(|packet| packet.track == video_index)
                    .cloned()
                    .collect();
                // Match the rate the temporal clock actually uses: an edit can
                // select a different-rate window than the full source track.
                let decode_packets = select_packets_for_presentation_edit(
                    media.tracks[video_index].presentation_edit,
                    &packets,
                );
                estimate_source_rational_fps(decode_packets)
            }
            None => RationalFps::new(30, 1)?,
        }
    } else {
        RationalFps::new(30, 1)?
    };
    let effective_speed = if temporal.is_active() {
        temporal.effective_speed(src_fps)?
    } else {
        1.0
    };
    let speed_changed = !SpeedFactor::is_unity_value(effective_speed);
    let keeps_audio = item.external_audio().is_some()
        || media
            .tracks
            .iter()
            .any(|track| track.codec.is_audio() && item.audio_action() != AudioTrackAction::Drop);
    // Only a file whose audio survives needs one shared video clock; without
    // audio each encoded video track may keep its own source-derived rate.
    check_video_clocks_for_kept_audio(&media, temporal, src_fps, keeps_audio)?;
    if speed_changed {
        // Copied timed-text packets keep their cue times and durations; only
        // the track origin moves, so cues would drift against the sped-up
        // video. Reject instead of writing a desynchronised track.
        if media
            .tracks
            .iter()
            .any(|track| track.codec == VideoCodec::TimedText)
        {
            return Err(PipelineError::TemporalFilterFailed {
                reason: "video speed/fps conform does not retime timed-text cues yet".to_owned(),
            });
        }
        // Defense in depth: packets cannot follow a new timeline.
        if media
            .tracks
            .iter()
            .any(|track| track.codec.is_audio() && item.audio_action() == AudioTrackAction::Copy)
        {
            return Err(PipelineError::TemporalFilterFailed {
                reason: "audio stream copy cannot follow a video speed change; re-encode the audio or pass --acodec none".to_owned(),
            });
        }
        admit_kept_audio_timeline(
            audio_filter,
            effective_speed,
            temporal.is_active().then_some(src_fps),
            keeps_audio,
            speed_changed,
        )?;
    }
    // Both speed edits and trims locate audio samples by decoded frame index.
    // A gapped source cannot be located that way (its packet PTS gaps are lost
    // when decoded samples are concatenated), so refuse before any worker starts.
    reject_gapped_audio_rewrite(
        &media,
        item.audio_action(),
        speed_changed,
        temporal.trim().is_some(),
    )?;
    // One file-level origin for every track: copied/NVENC packets carry source
    // timestamps, while CPU-encoded video and decoded audio start at zero
    // relative to their own source track. Rebasing both onto this origin keeps
    // the input's inter-track spacing instead of zeroing each track separately.
    let needs_rebase = has_external_audio
        || media.tracks.iter().any(|track| {
            (track.codec.is_video() && matches!(item.video_action(), VideoTrackAction::Encode(_)))
                || (track.codec.is_audio()
                    && matches!(item.audio_action(), AudioTrackAction::Encode(_)))
        });
    let rebase = needs_rebase.then_some(origin);
    let unsupported = |codec: VideoCodec| PipelineError::RemuxFailed {
        path: target.to_path_buf(),
        reason: DomainError::UnsupportedVideoCodec {
            codec,
            container: format,
        }
        .to_string(),
    };

    // Partition once, without cloning packets once per track.
    let mut per_track: Vec<Vec<ContainerPacket>> = vec![Vec::new(); media.tracks.len()];
    for packet in media.packets {
        if let Some(slot) = per_track.get_mut(packet.track) {
            slot.push(packet);
        }
    }
    let track_origins = per_track
        .iter()
        .map(|packets| packets.iter().map(|packet| packet.pts).min().unwrap_or(0))
        .collect::<Vec<_>>();
    // Copied tracks emit one packet per source packet; reserve only the slots
    // that survive into the output. Dropped PCM tracks can hold millions of
    // small packets and encoded tracks emit far fewer, so counting them here
    // would reserve hundreds of MiB for packets never written.
    let source_packet_count: usize = media
        .tracks
        .iter()
        .enumerate()
        .map(|(index, track)| {
            let copied = if track.codec.is_video() {
                matches!(item.video_action(), VideoTrackAction::Copy)
            } else if track.codec.is_audio() {
                matches!(item.audio_action(), AudioTrackAction::Copy)
            } else {
                true // timed text is copy-only
            };
            if copied { per_track[index].len() } else { 0 }
        })
        .sum();

    // Fail before any worker starts if a target codec cannot be carried.
    for track in &media.tracks {
        let codec = if track.codec.is_video() {
            match item.video_action() {
                VideoTrackAction::Copy => track.codec,
                VideoTrackAction::Encode(mode) => mode.codec().as_video_codec(),
            }
        } else if track.codec.is_audio() {
            match item.audio_action() {
                AudioTrackAction::Copy => track.codec,
                AudioTrackAction::Encode(config) => config.codec().as_video_codec(),
                AudioTrackAction::Drop => continue,
            }
        } else {
            track.codec
        };
        if !codec.supported_in(format) {
            return Err(unsupported(codec));
        }
    }
    if let Some(ext) = item.external_audio()
        && !ext.codec().supported_in(format)
    {
        return Err(unsupported(ext.codec().as_video_codec()));
    }

    // Pre-sized slots preserve source track order even when the two encoder
    // workers finish in a different order. The external track occupies the
    // slot just past the source tracks and is compacted with them later.
    let track_slots = media.tracks.len() + usize::from(item.external_audio().is_some());
    let mut tracks: Vec<Option<ContainerTrack>> = vec![None; track_slots];
    let mut packets = Vec::with_capacity(source_packet_count);
    let mut audio_jobs: Vec<AudioJob> = Vec::new();
    let mut video_jobs = Vec::new();

    // Shared by copied packets and video decode/encode callbacks so intra-file
    // progress is cumulative across every track of this one file.
    let work_done = AtomicU64::new(0);
    for (index, source_track) in media.tracks.iter().enumerate() {
        let track_packets = std::mem::take(&mut per_track[index]);
        let new_index = index;
        let track_origin = track_origins[index];
        match (source_track.codec.is_video(), source_track.codec.is_audio()) {
            (true, _) => match item.video_action() {
                // Defense in depth for direct callers: the batch entry point
                // rejects this before any worker starts, but a copied track
                // must never silently ignore an active temporal filter.
                VideoTrackAction::Copy if temporal.is_active() => {
                    return Err(PipelineError::TemporalFilterFailed {
                        reason: "video stream copy cannot apply a temporal filter; re-encode the video or disable the temporal filter".to_owned(),
                    });
                }
                VideoTrackAction::Copy => copy_track(
                    source_track,
                    track_packets,
                    new_index,
                    rebase,
                    target,
                    &mut tracks,
                    &mut packets,
                    intra_progress,
                    &work_done,
                )?,
                VideoTrackAction::Encode(mode) => {
                    video_jobs.push(VideoEncodeJob {
                        source_track: source_track.clone(),
                        track_packets,
                        mode,
                        decode_mode: item.decode_mode(),
                        new_index,
                        track_origin,
                    });
                }
            },
            (false, true) => match item.audio_action() {
                AudioTrackAction::Copy => copy_track(
                    source_track,
                    track_packets,
                    new_index,
                    rebase,
                    target,
                    &mut tracks,
                    &mut packets,
                    intra_progress,
                    &work_done,
                )?,
                AudioTrackAction::Encode(config) => {
                    audio_jobs.push(AudioJob::Source(AudioEncodeJob {
                        source_track: source_track.clone(),
                        track_packets,
                        codec: config.codec(),
                        config,
                        new_index,
                        track_origin,
                    }));
                }
                AudioTrackAction::Drop => {}
            },
            // Timed text is copy-only. The domain already allows it in MOV/MP4
            // and skips it in codec validation, so execution must not abort.
            (false, false) => copy_track(
                source_track,
                track_packets,
                new_index,
                rebase,
                target,
                &mut tracks,
                &mut packets,
                intra_progress,
                &work_done,
            )?,
        }
    }
    if let Some(ext) = item.external_audio() {
        audio_jobs.push(AudioJob::External(ExternalAudioJob {
            track: ext.clone(),
            new_index: media.tracks.len(),
        }));
    }

    // A speed change rescales each track's lead-in independently, so every
    // track is measured from the earliest *visible* start among surviving
    // source tracks. Replacement audio already starts at zero; measuring from
    // the same source-defined origin rebases the surviving video (and any
    // retained source audio) onto that zero instead of leaving a scaled lead-in
    // gap against the replacement track. The earliest source start maps to
    // zero, so the external track needs no further shift.
    let video_starts = video_jobs.iter().map(|job| {
        temporal_first_visible_pts(
            job.source_track.presentation_edit,
            &job.track_packets,
            job.track_origin,
        )
    });
    let audio_starts = audio_jobs.iter().filter_map(|job| match job {
        AudioJob::Source(job) => Some(audio_visible_start(&job.source_track, job.track_origin)),
        AudioJob::External(_) => None,
    });
    let min_visible_origin = video_starts.chain(audio_starts).min().unwrap_or(0);
    let scaled_shift =
        |visible_start: i64| speed_scaled_shift(visible_start, min_visible_origin, effective_speed);
    let trim = temporal.trim();
    // Visible video lead-in. A trim clock already rebases kept frames to the
    // trim start, so its lead-in is measured from that start rather than from
    // the absolute source timestamp; without a trim it is the first visible
    // frame's source position.
    let video_lead_in = |job: &VideoEncodeJob| {
        temporal_video_origin(
            job.source_track.presentation_edit,
            &job.track_packets,
            job.track_origin,
            trim,
            origin,
        )
    };
    // Scaled lead-in for sped-up video. A trim clock already offsets kept
    // frames by their distance from the trim start (scaled by speed), so adding
    // that gap again here would shift video against the unshifted audio. Only
    // the non-trim path needs the shared-origin lead-in adjustment.
    let video_scaled_lead_in = |job: &VideoEncodeJob| {
        speed_scaled_video_lead_in(
            video_lead_in(job),
            min_visible_origin,
            trim.is_some(),
            effective_speed,
        )
    };

    let cancelled = AtomicBool::new(false);
    let audio_failed = AtomicBool::new(false);
    let constant_opus_tail = format == VideoContainerFormat::Avi;
    thread::scope(
        |scope| -> Result<(u64, u64, u64, Option<String>), PipelineError> {
            let (audio_tx, audio_rx) = if audio_jobs.is_empty() {
                (None, None)
            } else {
                let (tx, rx) = mpsc::sync_channel::<AudioWorkerEvent>(AUDIO_QUEUE_CAPACITY);
                (Some(tx), Some(rx))
            };
            // The audio worker is a `move` closure: capture the shared counter
            // by reference (references are `Copy`) exactly like `cancelled`.
            let audio_work_done = &work_done;
            let audio_handle = if let Some(audio_tx) = &audio_tx {
                let audio_tx = audio_tx.clone();
                let jobs = &audio_jobs;
                let cancelled = &cancelled;
                let audio_failed = &audio_failed;
                Some(
                    thread::Builder::new()
                        .name("fastconv-audio-worker".to_owned())
                        .spawn_scoped(scope, move || -> Result<(), PipelineError> {
                            for job in jobs {
                                if cancelled.load(Ordering::Acquire) {
                                    break;
                                }
                                let result = match job {
                                    AudioJob::Source(job) => {
                                        let decoded_origin = audio_decoded_origin(
                                            &job.source_track,
                                            job.track_origin,
                                        );
                                        let visible_start = audio_visible_start(
                                            &job.source_track,
                                            job.track_origin,
                                        );
                                        // The encoder emits its first packet at
                                        // zero. After trimming, that sample is
                                        // the first *retained* one, which may
                                        // start after the trim window: shift by
                                        // its file-relative lead-in (scaled by
                                        // playback speed) so it stays aligned
                                        // with the trimmed video. A track that
                                        // starts at the trim start gets zero.
                                        let rebase = if let Some(trim) = audio_filter.trim() {
                                            Some((
                                                audio_trim_lead_in(
                                                    audio_first_visible_sample_pts(
                                                        &job.source_track,
                                                        job.track_origin,
                                                        origin,
                                                    ),
                                                    trim,
                                                    effective_speed,
                                                ),
                                                0,
                                            ))
                                        } else if speed_changed {
                                            Some((scaled_shift(visible_start), 0))
                                        } else {
                                            needs_rebase.then_some((decoded_origin, origin))
                                        };
                                        let ctx = AudioStreamContext {
                                            new_index: job.new_index,
                                            rebase,
                                            constant_opus_tail,
                                            cancelled,
                                            audio_tx: &audio_tx,
                                            observer,
                                        };
                                        transcode_audio_track_streaming(
                                            source,
                                            &job.source_track,
                                            &job.track_packets,
                                            job.codec,
                                            job.config,
                                            &ctx,
                                            job.track_origin,
                                            origin,
                                            audio_filter,
                                            budget.max_scratch_bytes_usize(),
                                            effective_speed,
                                            speed_changed,
                                        )
                                    }
                                    AudioJob::External(job) => {
                                        let ext = &job.track;
                                        match crate::audio::decode_audio_source_f32(
                                            ext.source(),
                                            ext.input_format(),
                                            &ext.stream(),
                                        ) {
                                            Ok((pcm, rate, channels)) => {
                                                // Replacement audio starts at zero on the shared
                                                // scaled timeline; surviving source tracks are
                                                // rebased onto that zero via `min_visible_origin`.
                                                let ctx = AudioStreamContext {
                                                    new_index: job.new_index,
                                                    rebase: None,
                                                    constant_opus_tail,
                                                    cancelled,
                                                    audio_tx: &audio_tx,
                                                    observer,
                                                };
                                                transcode_external_audio_stream(
                                                    ext.source(),
                                                    &pcm,
                                                    rate,
                                                    channels,
                                                    ext.codec(),
                                                    ext.config(),
                                                    &ctx,
                                                    audio_filter,
                                                    budget.max_scratch_bytes_usize(),
                                                    effective_speed,
                                                )
                                            }
                                            Err(err) => Err(err),
                                        }
                                    }
                                };
                                if let Err(err) = result {
                                    audio_failed.store(true, Ordering::Release);
                                    return Err(err);
                                }
                                // Encoded audio packets also constitute file
                                // work: without this the determinate bar would
                                // stall below 100% while the audio track
                                // encodes, then jump at finish.
                                if let Some(progress) = intra_progress {
                                    let units = match job {
                                        AudioJob::Source(job) => {
                                            u64::try_from(job.track_packets.len())
                                                .unwrap_or(u64::MAX)
                                        }
                                        // External audio adds packets outside
                                        // the source packet total.
                                        AudioJob::External(_) => 0,
                                    };
                                    if units > 0 {
                                        let done = audio_work_done
                                            .fetch_add(units, Ordering::Relaxed)
                                            .saturating_add(units);
                                        progress.update_before_commit(done);
                                    }
                                }
                            }
                            Ok(())
                        })
                        .map_err(PipelineError::WorkerStartFailed)?,
                )
            } else {
                None
            };
            // Only the worker's clone stays alive, so a blocking drain ends
            // exactly when the worker finishes.
            drop(audio_tx);

            let mut frames_processed = 0_u64;
            let mut hardware_device = None;
            let mut video_error = None;
            'video: for job in &video_jobs {
                if observer.is_cancelled() {
                    video_error = Some(PipelineError::Cancelled);
                    break 'video;
                }
                match job.mode {
                    VideoEncodeMode::NvencH264 { .. } | VideoEncodeMode::NvencHevc { .. } => {
                        if filter.is_active() && job.decode_mode == VideoDecodeMode::Nvdec {
                            video_error = Some(PipelineError::SpatialFilterFailed {
                                reason: "spatial filters are incompatible with strict NVDEC zero-copy; use --hwdecode cpu".to_owned(),
                            });
                            break 'video;
                        }
                        let (stream, frames, device) = match match job.decode_mode {
                            VideoDecodeMode::Nvdec => {
                                crate::gpu::nvenc::encode_video_nvdec_nvenc_streaming_with_filters(
                                    &job.source_track,
                                    &job.track_packets,
                                    job.source_track.codec,
                                    job.mode,
                                    job.new_index,
                                    origin,
                                    temporal,
                                    || {
                                        // Frame-boundary hook: stop GPU work on
                                        // cancellation instead of encoding the
                                        // rest of the clip before the final
                                        // commit gate can reject the output.
                                        if observer.is_cancelled() {
                                            return Err(PipelineError::Cancelled);
                                        }
                                        if let Some(progress) = intra_progress {
                                            let done = work_done
                                                .fetch_add(1, Ordering::Relaxed)
                                                .saturating_add(1);
                                            progress.update_before_commit(done);
                                        }
                                        drain_audio_nonblocking(
                                            audio_rx.as_ref(),
                                            &audio_failed,
                                            &mut tracks,
                                            &mut packets,
                                        )
                                    },
                                )
                            }
                            VideoDecodeMode::Cpu => {
                                crate::gpu::nvenc::encode_video_nvenc_streaming_with_filters(
                                    source,
                                    &job.source_track,
                                    &job.track_packets,
                                    job.mode,
                                    job.new_index,
                                    origin,
                                    filter,
                                    temporal,
                                    budget.max_scratch_bytes_usize(),
                                    memory_cap,
                                    || {
                                        // Frame-boundary hook: stop GPU work on
                                        // cancellation instead of encoding the
                                        // rest of the clip before the final
                                        // commit gate can reject the output.
                                        if observer.is_cancelled() {
                                            return Err(PipelineError::Cancelled);
                                        }
                                        if let Some(progress) = intra_progress {
                                            let done = work_done
                                                .fetch_add(1, Ordering::Relaxed)
                                                .saturating_add(1);
                                            progress.update_before_commit(done);
                                        }
                                        drain_audio_nonblocking(
                                            audio_rx.as_ref(),
                                            &audio_failed,
                                            &mut tracks,
                                            &mut packets,
                                        )
                                    },
                                )
                            }
                            // A MediaCodec decode cannot feed an NVENC encoder.
                            // The validated plan rejects this pairing; keep the
                            // arm explicit rather than pretending CPU decode.
                            VideoDecodeMode::MediaCodec => {
                                Err(PipelineError::BackendNotImplemented(HardwareBackend::Gpu(
                                    GpuBackend::MediaCodec,
                                )))
                            }
                        } {
                            Ok(result) => {
                                decoded_video.push(job.decode_mode);
                                result
                            }
                            Err(err) => {
                                video_error = Some(err);
                                break 'video;
                            }
                        };
                        finalize_hw_encoded_track(
                            stream,
                            frames,
                            device,
                            job,
                            temporal.is_active(),
                            trim.is_some(),
                            needs_rebase,
                            speed_changed,
                            origin,
                            video_lead_in(job),
                            video_scaled_lead_in(job),
                            &mut tracks,
                            &mut packets,
                            &mut frames_processed,
                            &mut hardware_device,
                        );
                    }
                    VideoEncodeMode::MediaCodecH264 { .. }
                    | VideoEncodeMode::MediaCodecHevc { .. }
                    | VideoEncodeMode::MediaCodecAv1 { .. } => {
                        // MediaCodec Surface zero-copy cannot feed CPU filters:
                        // reject them at the execution boundary too.
                        if filter.is_active() && job.decode_mode.is_mediacodec() {
                            video_error = Some(PipelineError::SpatialFilterFailed {
                                reason: "pixel filters are incompatible with MediaCodec Surface zero-copy; use --hwdecode cpu"
                                    .to_owned(),
                            });
                            break 'video;
                        }
                        if temporal.is_active() && job.decode_mode.is_mediacodec() {
                            video_error = Some(PipelineError::TemporalFilterFailed {
                                reason: "temporal filters are incompatible with MediaCodec Surface zero-copy; use --hwdecode cpu".to_owned(),
                            });
                            break 'video;
                        }
                        let (stream, frames, device) = match match job.decode_mode {
                            VideoDecodeMode::MediaCodec => {
                                crate::gpu::mediacodec::encode_video_mediacodec_surface_streaming(
                                    source,
                                    &job.source_track,
                                    &job.track_packets,
                                    job.mode,
                                    job.new_index,
                                    usize::try_from(memory_cap).unwrap_or(usize::MAX),
                                    || {
                                        if observer.is_cancelled() {
                                            return Err(PipelineError::Cancelled);
                                        }
                                        if let Some(progress) = intra_progress {
                                            let done = work_done
                                                .fetch_add(1, Ordering::Relaxed)
                                                .saturating_add(1);
                                            progress.update_before_commit(done);
                                        }
                                        drain_audio_nonblocking(
                                            audio_rx.as_ref(),
                                            &audio_failed,
                                            &mut tracks,
                                            &mut packets,
                                        )
                                    },
                                    &|| observer.is_cancelled(),
                                )
                            }
                            VideoDecodeMode::Cpu => {
                                crate::gpu::mediacodec::encode_video_mediacodec_cpu_decode_streaming(
                                    source,
                                    &job.source_track,
                                    &job.track_packets,
                                    job.mode,
                                    job.new_index,
                                    origin,
                                    filter,
                                    temporal,
                                    budget.max_scratch_bytes_usize(),
                                    memory_cap,
                                    || {
                                        if observer.is_cancelled() {
                                            return Err(PipelineError::Cancelled);
                                        }
                                        if let Some(progress) = intra_progress {
                                            let done = work_done
                                                .fetch_add(1, Ordering::Relaxed)
                                                .saturating_add(1);
                                            progress.update_before_commit(done);
                                        }
                                        drain_audio_nonblocking(
                                            audio_rx.as_ref(),
                                            &audio_failed,
                                            &mut tracks,
                                            &mut packets,
                                        )
                                    },
                                    &|| observer.is_cancelled(),
                                )
                            }
                            // An NVDEC decode cannot feed a MediaCodec encoder.
                            VideoDecodeMode::Nvdec => Err(PipelineError::BackendNotImplemented(
                                HardwareBackend::Gpu(GpuBackend::Nvenc),
                            )),
                        } {
                            Ok(result) => {
                                decoded_video.push(job.decode_mode);
                                result
                            }
                            Err(err) => {
                                video_error = Some(err);
                                break 'video;
                            }
                        };
                        finalize_hw_encoded_track(
                            stream,
                            frames,
                            device,
                            job,
                            temporal.is_active(),
                            trim.is_some(),
                            needs_rebase,
                            speed_changed,
                            origin,
                            video_lead_in(job),
                            video_scaled_lead_in(job),
                            &mut tracks,
                            &mut packets,
                            &mut frames_processed,
                            &mut hardware_device,
                        );
                    }
                    VideoEncodeMode::CpuGif { .. }
                    | VideoEncodeMode::CpuWebp { .. }
                    | VideoEncodeMode::CpuApng { .. }
                    | VideoEncodeMode::CpuJxl { .. }
                    | VideoEncodeMode::CpuAvif { .. }
                    | VideoEncodeMode::CpuHeic { .. } => {
                        video_error = Some(encode_error(
                            source,
                            "animation output must be encoded before container muxing",
                        ));
                        break 'video;
                    }
                    VideoEncodeMode::CpuH264 { .. }
                    | VideoEncodeMode::CpuAv1 { .. }
                    | VideoEncodeMode::CpuVp9 { .. }
                    | VideoEncodeMode::CpuMjpeg { .. } => {
                        if let Err(err) = drain_audio_nonblocking(
                            audio_rx.as_ref(),
                            &audio_failed,
                            &mut tracks,
                            &mut packets,
                        ) {
                            video_error = Some(err);
                            break 'video;
                        }
                        // Decide the declared output rate before any frame is
                        // decoded: the temporal clock uses the edit-trimmed
                        // source span, exactly as the old full-clip path did.
                        // Non-temporal transcodes must keep every packet (and
                        // thus the full edit list) byte-for-byte as before.
                        let source_packets = if temporal.is_active() {
                            select_packets_for_presentation_edit(
                                job.source_track.presentation_edit,
                                &job.track_packets,
                            )
                        } else {
                            job.track_packets.as_slice()
                        };
                        let out_fps = if temporal.is_active() {
                            match temporal.output_fps(estimate_source_rational_fps(source_packets))
                            {
                                Ok(fps) => Some(fps),
                                Err(err) => {
                                    video_error = Some(err);
                                    break 'video;
                                }
                            }
                        } else {
                            None
                        };
                        let (fps_num, fps_den) = match out_fps {
                            Some(fps) => (fps.numerator(), fps.denominator()),
                            None => CpuVideoStreamEncoder::fps_from_packets(&job.track_packets),
                        };
                        let src_width = u32::from(job.source_track.width.unwrap_or(0));
                        let src_height = u32::from(job.source_track.height.unwrap_or(0));
                        let (dst_width, dst_height) = if filter.is_active() {
                            match filter.target_dimensions(src_width, src_height) {
                                Ok(dimensions) => dimensions,
                                Err(err) => {
                                    video_error = Some(err);
                                    break 'video;
                                }
                            }
                        } else {
                            (src_width, src_height)
                        };
                        // Only live buffers belong in the budget: the decoder's
                        // NV12 + planar scratch, one reusable filter destination
                        // and the filter's private workspace. Source duration
                        // never contributes.
                        let filter_workspace =
                            filter.workspace_bytes(src_width, src_height, dst_width, dst_height);
                        if filter.is_active() && filter_workspace > budget.max_scratch_bytes().get()
                        {
                            video_error = Some(PipelineError::SpatialFilterFailed {
                                reason: format!(
                                    "spatial filter needs {filter_workspace} scratch bytes, exceeding the {}-byte budget",
                                    budget.max_scratch_bytes().get()
                                ),
                            });
                            break 'video;
                        }
                        let external_working_bytes =
                            streaming_source_working_bytes(src_width, src_height)
                                .saturating_add(estimated_plane_bytes(dst_width, dst_height, 1))
                                .saturating_add(filter_workspace);
                        if let Err(err) = enforce_decoded_budget(source, external_working_bytes) {
                            video_error = Some(err);
                            break 'video;
                        }
                        // The 1 GiB helper only guards full-clip paths. The
                        // streaming decoder allocates NV12 + planar scratch
                        // before the encoder can charge it, so enforce the
                        // tighter per-track ceiling up front as well.
                        if external_working_bytes > memory_cap {
                            video_error = Some(decode_error(
                                source,
                                format!(
                                    "decoded track needs {external_working_bytes} bytes, exceeding the {memory_cap}-byte streaming per-track budget"
                                ),
                            ));
                            break 'video;
                        }
                        let mut encoder = CpuVideoStreamEncoder::new(
                            source,
                            job.mode,
                            job.new_index,
                            fps_num,
                            fps_den,
                            external_working_bytes,
                            memory_cap,
                        );
                        if let Some(cap) = worker_cap {
                            encoder = encoder.with_worker_cap(cap);
                        }
                        let temporal_active = temporal.is_active();
                        let mut temporal_state = if temporal_active {
                            match temporal
                                .new_state_for_fps(estimate_source_rational_fps(source_packets))
                            {
                                Ok(state) => Some(state),
                                Err(err) => {
                                    video_error = Some(err);
                                    break 'video;
                                }
                            }
                        } else {
                            None
                        };
                        let mut filter_state =
                            filter.new_state_with_max_bytes(budget.max_scratch_bytes_usize());
                        let mut destination = Yuv420Destination::default();
                        let mut first_emitted_pts: Option<i64> = None;
                        let mut emitted_frames: u64 = 0;
                        let mut decoded_frames: u64 = 0;
                        let decode_result = decode_video_track_yuv420_streaming(
                            source,
                            &job.source_track,
                            source_packets,
                            encoder.source_working_limit(),
                            |decoded| {
                                if observer.is_cancelled() {
                                    return Err(PipelineError::Cancelled);
                                }
                                // Track metadata can undercharge a packet whose
                                // coded dimensions differ (e.g. MJPEG). Charge
                                // the decoder scratch together with the retained
                                // filter destination and live workspace BEFORE
                                // the temporal gate, so a dropped frame cannot
                                // bypass the combined per-track reservation.
                                let (target_width, target_height) = if filter.is_active() {
                                    filter.target_dimensions(decoded.width, decoded.height)?
                                } else {
                                    (decoded.width, decoded.height)
                                };
                                let destination_retained =
                                    frame_yuv_bytes_destination(&destination);
                                let destination_growth =
                                    estimated_plane_bytes(target_width, target_height, 1);
                                // A same-size filter reuses the retained
                                // destination: charge that allocation once.
                                // Only a real growth keeps the old and new
                                // planes alive together.
                                let destination_peak = if destination_retained >= destination_growth
                                {
                                    destination_retained
                                } else {
                                    destination_retained.saturating_add(destination_growth)
                                };
                                let combined_working_bytes =
                                    streaming_source_working_bytes(decoded.width, decoded.height)
                                        .saturating_add(destination_peak)
                                        .saturating_add(filter.workspace_bytes(
                                            decoded.width,
                                            decoded.height,
                                            target_width,
                                            target_height,
                                        ));
                                encoder.charge_external_bytes(combined_working_bytes)?;
                                decoded_frames = decoded_frames.saturating_add(1);
                                if let Some(progress) = intra_progress {
                                    let done =
                                        work_done.fetch_add(1, Ordering::Relaxed).saturating_add(1);
                                    progress.update_before_commit(done);
                                }
                                if decoded_frames.is_multiple_of(16) {
                                    drain_audio_nonblocking(
                                        audio_rx.as_ref(),
                                        &audio_failed,
                                        &mut tracks,
                                        &mut packets,
                                    )?;
                                }
                                // Without a temporal clock the edit stays on the
                                // output track and is applied by the muxer.
                                // Dropping pre-edit frames here would apply it
                                // twice, so only the active clock gates frames.
                                let emission = if temporal_active {
                                    let Some((_, edit_duration_us)) = presentation_edit_frame_time(
                                        job.source_track.presentation_edit,
                                        decoded.pts_us,
                                        decoded.duration_us,
                                    ) else {
                                        return Ok(());
                                    };
                                    // `--trim` addresses the shared file clock;
                                    // the edit only gates visibility and clips
                                    // this frame's duration.
                                    let timeline_pts_us =
                                        temporal_clock_pts(decoded.pts_us, origin, true);
                                    let state = temporal_state.as_mut().ok_or_else(|| {
                                        PipelineError::TemporalFilterFailed {
                                            reason: "temporal filter state is missing".to_owned(),
                                        }
                                    })?;
                                    let emission = temporal.next_frame(
                                        state,
                                        timeline_pts_us,
                                        edit_duration_us,
                                    )?;
                                    if emission.is_dropped() {
                                        return Ok(());
                                    }
                                    Some(emission)
                                } else {
                                    None
                                };
                                let (out_width, out_height, y, u, v) = if filter.is_active() {
                                    let (width, height) = (target_width, target_height);
                                    if !width.is_multiple_of(2) || !height.is_multiple_of(2) {
                                        return Err(encode_error(
                                            source,
                                            format!(
                                                "spatial filter produced odd 4:2:0 dimensions {width}x{height}"
                                            ),
                                        ));
                                    }
                                    // The combined live set was already admitted
                                    // before the temporal gate, including for
                                    // dropped frames. It also bounds this resize.
                                    enforce_decoded_budget(source, combined_working_bytes)?;
                                    filter.filter_yuv420(
                                        &mut filter_state,
                                        &mut destination,
                                        Yuv420Source {
                                            y: &decoded.y,
                                            u: &decoded.u,
                                            v: &decoded.v,
                                            width: decoded.width,
                                            height: decoded.height,
                                            color: decoded.color,
                                        },
                                    )?;
                                    (
                                        width,
                                        height,
                                        &destination.y,
                                        &destination.u,
                                        &destination.v,
                                    )
                                } else {
                                    (
                                        decoded.width,
                                        decoded.height,
                                        &decoded.y,
                                        &decoded.u,
                                        &decoded.v,
                                    )
                                };
                                let count = emission.map_or(1, TemporalEmission::count);
                                for offset in 0..count {
                                    let (pts_us, frame_duration_us) = match emission {
                                        Some(emission) => {
                                            let timing = emission.timing(offset);
                                            (timing.pts_us, timing.duration_us)
                                        }
                                        None => (decoded.pts_us, decoded.duration_us),
                                    };
                                    if first_emitted_pts.is_none() {
                                        first_emitted_pts = Some(pts_us);
                                    }
                                    encoder.push_frame(Yuv420FrameRef {
                                        width: out_width,
                                        height: out_height,
                                        y,
                                        u,
                                        v,
                                        pts_us,
                                        duration_us: frame_duration_us,
                                        color: decoded.color,
                                    })?;
                                    emitted_frames = emitted_frames.saturating_add(1);
                                }
                                Ok(())
                            },
                        );
                        if let Err(err) = decode_result {
                            video_error = Some(err);
                            break 'video;
                        }
                        if temporal_active
                            && emitted_frames == 0
                            && let Some(trim) = temporal.trim()
                        {
                            video_error = Some(decode_error(
                                source,
                                format!("trim {trim} selects no video frames from this track"),
                            ));
                            break 'video;
                        }
                        decoded_video.push(job.decode_mode);
                        // An audio worker failure during decode must stop the job
                        // before the (much longer) CPU encode starts.
                        if let Err(err) = drain_audio_nonblocking(
                            audio_rx.as_ref(),
                            &audio_failed,
                            &mut tracks,
                            &mut packets,
                        ) {
                            video_error = Some(err);
                            break 'video;
                        }
                        let mut stream = match encoder.finish() {
                            Ok(stream) => stream,
                            Err(err) => {
                                video_error = Some(err);
                                break 'video;
                            }
                        };
                        frames_processed = frames_processed.saturating_add(emitted_frames);
                        stream.track.presentation_edit = if temporal.is_active() {
                            // The temporal decoder retimestamped every kept
                            // frame to the visible edit interval, so the
                            // source edit no longer describes the output.
                            None
                        } else {
                            job.source_track.presentation_edit
                        };
                        if needs_rebase && !speed_changed {
                            // Rebase from the first visible frame's source
                            // position (not edit.start_us) so a leading gap is
                            // preserved. A trim clock already emits
                            // trim-relative PTS, so its only valid lead-in is
                            // zero; adding the absolute source start would
                            // shift a trimmed track by that start time.
                            let temporal_active = temporal.is_active();
                            let (encoded_origin, base) = if temporal_active {
                                if trim.is_some() {
                                    (0, 0)
                                } else {
                                    // Clock output is file-relative: remove
                                    // the shared origin from the absolute
                                    // first-visible position exactly once.
                                    (video_lead_in(job), origin)
                                }
                            } else {
                                (job.track_origin, origin)
                            };
                            rebase_encoded_packets(&mut stream.packets, encoded_origin, base);
                            stream.track.presentation_edit = stream
                                .track
                                .presentation_edit
                                .map(|edit| edit.shifted(origin.saturating_neg()));
                        } else if speed_changed {
                            rebase_encoded_packets(
                                &mut stream.packets,
                                cpu_video_speed_lead_in(
                                    first_emitted_pts,
                                    trim.is_some(),
                                    video_scaled_lead_in(job),
                                ),
                                0,
                            );
                        }
                        for packet in &mut stream.packets {
                            packet.track = job.new_index;
                        }
                        if let Some(slot) = tracks.get_mut(job.new_index) {
                            *slot = Some(stream.track);
                        }
                        packets.extend(stream.packets);
                        if let Err(err) = drain_audio_nonblocking(
                            audio_rx.as_ref(),
                            &audio_failed,
                            &mut tracks,
                            &mut packets,
                        ) {
                            video_error = Some(err);
                            break 'video;
                        }
                    }
                }
            }

            let mut audio_result = Ok(());
            if let Some(handle) = audio_handle {
                if video_error.is_none() {
                    // The worker owns the only remaining sender.
                    if let Some(rx) = &audio_rx {
                        while let Ok(event) = rx.recv() {
                            apply_audio_event(event, &mut tracks, &mut packets);
                        }
                    }
                } else {
                    cancelled.store(true, Ordering::Release);
                    // Drop the receiver before joining: a worker blocked in send
                    // must be released immediately, not after it fills the queue.
                    drop(audio_rx);
                }
                audio_result = match handle.join() {
                    Ok(result) => result,
                    Err(_) => Err(PipelineError::WorkerPanicked),
                };
            }
            audio_result?;
            if let Some(err) = video_error {
                if matches!(&err, PipelineError::RemuxFailed { reason, .. } if reason == AUDIO_ABORT_REASON)
                {
                    return Err(audio_abort_error());
                }
                return Err(err);
            }

            // A dropped audio track leaves its pre-sized slot empty. Compact the
            // surviving tracks and remap every packet onto the dense indices so
            // the muxer never sees a hole or a packet for a removed track.
            let mut index_map = vec![None; track_slots];
            let mut staged_tracks = Vec::with_capacity(tracks.len());
            for (old_index, slot) in tracks.into_iter().enumerate() {
                if let Some(track) = slot {
                    index_map[old_index] = Some(staged_tracks.len());
                    staged_tracks.push(track);
                }
            }
            if staged_tracks.is_empty() || packets.is_empty() {
                return Err(PipelineError::RemuxFailed {
                    path: target.to_path_buf(),
                    reason: "source has no supported tracks to transcode".to_owned(),
                });
            }
            packets.retain(|packet| index_map.get(packet.track).is_some_and(Option::is_some));
            for packet in &mut packets {
                if let Some(new_index) = index_map.get(packet.track).copied().flatten() {
                    packet.track = new_index;
                }
            }
            sort_packets_decode_order(&mut packets);
            let out_media = crate::video_container::ContainerMedia {
                tracks: staged_tracks,
                packets,
            };
            let staging = StagingTarget::create_with_handle(target, tag)?;
            mux_video(staging.file()?, target, format, &out_media)?;
            staging.commit_if(observer)?;
            if let Some(progress) = intra_storage.as_ref() {
                intra_active.store(progress.finish(), Ordering::Relaxed);
            }
            Ok((
                frames_processed,
                input_size(source),
                input_size(target),
                hardware_device,
            ))
        },
    )
}

/// Worker admission under one lock: checking cancellation and claiming the
/// next item are indivisible, so no worker can claim work after cancellation.
#[derive(Default)]
struct BatchAdmission {
    next: usize,
    cancelled: bool,
    failure: Option<PipelineError>,
}

impl BatchAdmission {
    fn claim(&mut self) -> Option<usize> {
        if self.cancelled {
            return None;
        }
        let index = self.next;
        self.next = self.next.saturating_add(1);
        Some(index)
    }

    fn stop(&mut self) {
        self.cancelled = true;
    }

    fn fail(&mut self, err: PipelineError) {
        if self.failure.is_none() {
            self.failure = Some(err);
        }
        self.stop();
    }
}

/// Executes a validated [`VideoTranscodePlan`] with bounded file-level
/// parallelism. NVENC items run sequentially so GPU sessions do not contend.
///
/// # Errors
///
/// Returns [`PipelineError`] if demuxing, decoding, encoding, muxing or staging
/// any item fails. No silent CPU fallback is ever performed.
// Worker setup, sequential/parallel dispatch and report construction stay together.
#[allow(clippy::too_many_lines)]
pub fn execute_video_transcode_batch(
    plan: &VideoTranscodePlan,
) -> Result<VideoTranscodeReport, PipelineError> {
    execute_video_transcode_batch_with_filter(plan, &NoopSpatialFilter)
}

/// Same transcode batch with an optional caller-provided spatial filter.
///
/// The filter is applied to CPU-decoded video frames before encoding and to
/// decoded animation frames before animation encoding. NVDEC zero-copy paths
/// reject an active filter with no silent CPU fallback.
///
/// # Errors
///
/// Returns [`PipelineError`] for the same failures as
/// [`execute_video_transcode_batch`], plus any error from the filter.
#[allow(clippy::too_many_lines)]
pub fn execute_video_transcode_batch_with_filter<F: SpatialFilter>(
    plan: &VideoTranscodePlan,
    filter: &F,
) -> Result<VideoTranscodeReport, PipelineError> {
    execute_video_transcode_batch_with_all_filters(
        plan,
        filter,
        &NoopTemporalFilter,
        &NoopAudioPcmFilter,
    )
}

/// Same transcode batch with optional caller-provided spatial and temporal
/// filters. Temporal frame dropping runs before any pixel resize on every
/// backend; kept frames are resized once and emitted with their new timing.
///
/// # Errors
///
/// Returns [`PipelineError`] for the same failures as
/// [`execute_video_transcode_batch`], plus any error from either filter.
#[allow(clippy::too_many_lines)]
pub fn execute_video_transcode_batch_with_filters<F: SpatialFilter, T: VideoTemporalFilter>(
    plan: &VideoTranscodePlan,
    filter: &F,
    temporal: &T,
) -> Result<VideoTranscodeReport, PipelineError> {
    execute_video_transcode_batch_with_all_filters(plan, filter, temporal, &NoopAudioPcmFilter)
}

/// Same transcode batch with spatial, temporal and PCM audio filters. An
/// inactive audio filter keeps every historical path untouched; an active one
/// retimes encoded audio alongside the video whenever `temporal` changes speed.
///
/// # Errors
///
/// Returns [`PipelineError`] for the same failures as
/// [`execute_video_transcode_batch`], plus any error from a filter.
#[allow(
    clippy::too_many_lines,
    reason = "The batch body mirrors the existing filtered entry point; splitting it would duplicate the same orchestration"
)]
pub fn execute_video_transcode_batch_with_all_filters<
    F: SpatialFilter,
    T: VideoTemporalFilter,
    A: AudioPcmFilter,
>(
    plan: &VideoTranscodePlan,
    filter: &F,
    temporal: &T,
    audio_filter: &A,
) -> Result<VideoTranscodeReport, PipelineError> {
    execute_video_transcode_batch_with_all_filters_and_context(
        plan,
        filter,
        temporal,
        audio_filter,
        &ExecutionContext::desktop_default(),
    )
}

/// Transcode batch with a caller-provided progress/cancellation observer.
///
/// # Errors
///
/// Returns [`PipelineError::Cancelled`] when requested, otherwise the same
/// errors as [`execute_video_transcode_batch`].
pub fn execute_video_transcode_batch_with_observer<O: ExecutionObserver>(
    plan: &VideoTranscodePlan,
    observer: &O,
) -> Result<VideoTranscodeReport, PipelineError> {
    execute_video_transcode_batch_with_all_filters_and_observer(
        plan,
        &NoopSpatialFilter,
        &NoopTemporalFilter,
        &NoopAudioPcmFilter,
        observer,
    )
}

/// Transcode batch with all filters and a progress/cancellation observer.
///
/// # Errors
///
/// Returns [`PipelineError`] for the same failures as
/// [`execute_video_transcode_batch_with_observer`], plus any filter error.
pub fn execute_video_transcode_batch_with_all_filters_and_observer<
    F: SpatialFilter,
    T: VideoTemporalFilter,
    A: AudioPcmFilter,
    O: ExecutionObserver,
>(
    plan: &VideoTranscodePlan,
    filter: &F,
    temporal: &T,
    audio_filter: &A,
    observer: &O,
) -> Result<VideoTranscodeReport, PipelineError> {
    let ctx = ExecutionContext::new(fastconv_domain::ResourceBudget::desktop_default(), observer);
    execute_video_transcode_batch_with_all_filters_and_context(
        plan,
        filter,
        temporal,
        audio_filter,
        &ctx,
    )
}

/// Budget- and observer-aware transcode batch with all filters.
///
/// # Errors
///
/// Returns [`PipelineError`] if a stage fails or the observer cancels.
#[allow(
    clippy::too_many_lines,
    reason = "budget admission, single-item and parallel dispatch share one batch execution funnel"
)]
pub fn execute_video_transcode_batch_with_all_filters_and_context<
    F: SpatialFilter,
    T: VideoTemporalFilter,
    A: AudioPcmFilter,
    O: ExecutionObserver,
>(
    plan: &VideoTranscodePlan,
    filter: &F,
    temporal: &T,
    audio_filter: &A,
    ctx: &ExecutionContext<'_, O>,
) -> Result<VideoTranscodeReport, PipelineError> {
    ctx.check_cancelled()?;
    let started = Instant::now();
    let items = plan.items();
    // A MediaCodec zero-copy Surface cannot carry a CPU pixel filter. Reject
    // the whole batch before dispatching any backend: dropping the filter or
    // silently re-decoding on CPU is forbidden. The check is on the encode
    // mode so a mixed batch cannot sneak one MediaCodec item past the gate.
    if filter.is_active() {
        for item in items {
            if matches!(
                item.video_action(),
                VideoTrackAction::Encode(mode)
                    if mode.backend() == HardwareBackend::Gpu(GpuBackend::MediaCodec)
            ) {
                fastconv_domain::validate_mediacodec_zero_copy_filters(item.decode_mode(), true)
                    .map_err(PipelineError::InvalidDomain)?;
            }
        }
    }
    // A MediaCodec zero-copy Surface cannot carry a temporal filter either.
    if temporal.is_active() {
        for item in items {
            if matches!(
                item.video_action(),
                VideoTrackAction::Encode(mode)
                    if mode.backend() == HardwareBackend::Gpu(GpuBackend::MediaCodec)
            ) && item.decode_mode().is_mediacodec()
            {
                return Err(PipelineError::TemporalFilterFailed {
                    reason: "temporal filters are incompatible with MediaCodec Surface zero-copy; use --hwdecode cpu".to_owned(),
                });
            }
        }
    }
    // Without the Android MediaCodec backend compiled in, reject the whole
    // batch here, before any per-file demux or track preparation, so no host
    // CPU/memory is spent on media that cannot produce the requested output.
    if !crate::gpu::mediacodec::mediacodec_compiled_in()
        && items.iter().any(|item| {
            matches!(
                item.video_action(),
                VideoTrackAction::Encode(mode)
                    if mode.backend() == HardwareBackend::Gpu(GpuBackend::MediaCodec)
            )
        })
    {
        return Err(PipelineError::BackendNotImplemented(HardwareBackend::Gpu(
            GpuBackend::MediaCodec,
        )));
    }
    // Stream copy keeps source frames and their timing verbatim, so an active
    // temporal filter's FPS/speed request would be silently ignored. Reject it
    // before any batch item starts, including --acodec none with --speed.
    if temporal.is_active()
        && items
            .iter()
            .any(|item| matches!(item.video_action(), VideoTrackAction::Copy))
    {
        return Err(PipelineError::TemporalFilterFailed {
            reason: "video stream copy cannot apply a temporal filter; re-encode the video or disable the temporal filter".to_owned(),
        });
    }
    let total_input: u64 = items.iter().map(|item| input_size(item.source())).sum();
    let uses_nvenc = items.iter().any(|item| {
        matches!(
            item.video_action(),
            VideoTrackAction::Encode(
                VideoEncodeMode::NvencH264 { .. } | VideoEncodeMode::NvencHevc { .. }
            )
        )
    });
    let uses_mediacodec = items.iter().any(|item| {
        matches!(
            item.video_action(),
            VideoTrackAction::Encode(mode)
                if mode.backend() == HardwareBackend::Gpu(GpuBackend::MediaCodec)
        )
    });
    let configured_threads = plan.worker_threads().get();
    // Hard ceilings apply to every preset; prefer_performance_cores only
    // steals scheduling, it never grants extra workers or files.
    let file_cap = ctx.budget.max_cpu_video_file_workers().get();
    let workers = if uses_nvenc {
        1
    } else {
        plan.effective_workers().get().min(file_cap).max(1)
    };
    let heavy_cap = ctx.budget.max_heavy_image_workers().get();
    let frame_workers = if items.len() == 1 {
        configured_threads.min(heavy_cap).max(1)
    } else {
        configured_threads
            .div_ceil(workers.max(1))
            .min(heavy_cap)
            .max(1)
    };
    let admission = Mutex::new(BatchAdmission::default());
    let frames = AtomicU64::new(0);
    let device: Mutex<Option<String>> = Mutex::new(None);
    let tag = AtomicUsize::new(0);
    let decoded_video: Mutex<Vec<VideoDecodeMode>> = Mutex::new(Vec::new());
    // Desktop keeps the exact 256 MiB streaming ceiling; a tighter scratch or
    // decoded-frame-pool cap wins so no codec-internal allocation can exceed the
    // caller's budget.
    let memory_cap = STREAMING_VIDEO_MEMORY_CAP_BYTES
        .min(ctx.budget.max_scratch_bytes().get())
        .min(ctx.budget.max_decoded_video_frame_pool_bytes().get())
        .min(crate::video_anim::animation_memory_limit(&ctx.budget));
    let anim_worker_cap = crate::video_anim::animation_worker_limit(&ctx.budget);
    let worker_cap = Some(ctx.budget.max_heavy_image_workers().get());
    let reporter = ProgressReporter::from_context(ctx);
    let total_items = u64::try_from(items.len()).unwrap_or(u64::MAX);
    // Only a single-file batch with an active observer reports frame/packet
    // progress inside the file; a multi-item batch keeps item-level reports.
    let intra_active = AtomicBool::new(false);
    let intra_reporter = (items.len() == 1 && ctx.observer.is_active()).then_some(&reporter);

    if items.len() == 1 {
        let mut modes = Vec::new();
        let (processed, _in, _out, hw) = transcode_file(
            &items[0],
            0,
            frame_workers,
            &mut modes,
            filter,
            temporal,
            audio_filter,
            ctx.observer,
            &ctx.budget,
            memory_cap,
            worker_cap,
            anim_worker_cap,
            intra_reporter,
            &intra_active,
        )?;
        frames.store(processed, Ordering::Relaxed);
        if !intra_active.load(Ordering::Relaxed) {
            reporter.report(total_items, Some(total_items));
        }
        if let Some(hw) = hw
            && let Ok(mut guard) = device.lock()
        {
            *guard = Some(hw);
        }
        if let Ok(mut guard) = decoded_video.lock() {
            guard.extend(modes);
        }
    } else {
        let completed_files = AtomicUsize::new(0);
        let intra_active = &intra_active;
        thread::scope(|scope| -> Result<(), PipelineError> {
            let mut handles = Vec::with_capacity(workers);
            let mut startup_error = None;
            for worker in 0..workers {
                let (admission, frames, device, tag, decoded_video) =
                    (&admission, &frames, &device, &tag, &decoded_video);
                let completed_files = &completed_files;
                let reporter = &reporter;
                let worker = thread::Builder::new()
                    .name(format!("fastconv-video-{worker}"))
                    .spawn_scoped(scope, move || {
                        while let Some(index) =
                            admission.lock().ok().and_then(|mut guard| guard.claim())
                        {
                            if ctx.observer.is_cancelled() {
                                if let Ok(mut guard) = admission.lock() {
                                    guard.fail(PipelineError::Cancelled);
                                }
                                break;
                            }
                            let Some(item) = items.get(index) else { break };
                            let my_tag = tag.fetch_add(1, Ordering::Relaxed);
                            let mut modes = Vec::new();
                            match transcode_file(
                                item,
                                my_tag,
                                frame_workers,
                                &mut modes,
                                filter,
                                temporal,
                                audio_filter,
                                ctx.observer,
                                &ctx.budget,
                                memory_cap,
                                worker_cap,
                                anim_worker_cap,
                                None,
                                intra_active,
                            ) {
                                Ok((processed, _in, _out, hw)) => {
                                    frames.fetch_add(processed, Ordering::Relaxed);
                                    // `index` is a claim position: a later file
                                    // can finish first, so report actual
                                    // completions instead of the queue index.
                                    let done = completed_files
                                        .fetch_add(1, Ordering::Relaxed)
                                        .saturating_add(1);
                                    reporter.report(
                                        u64::try_from(done).unwrap_or(u64::MAX),
                                        Some(total_items),
                                    );
                                    if let Some(hw) = hw
                                        && let Ok(mut guard) = device.lock()
                                        && guard.is_none()
                                    {
                                        *guard = Some(hw);
                                    }
                                    if let Ok(mut guard) = decoded_video.lock() {
                                        guard.extend(modes);
                                    }
                                }
                                Err(err) => {
                                    if let Ok(mut guard) = admission.lock() {
                                        guard.fail(err);
                                    }
                                    break;
                                }
                            }
                        }
                    });
                match worker {
                    Ok(handle) => handles.push(handle),
                    Err(err) => {
                        // Stop the workers already running from taking more
                        // items, then join all of them before propagating.
                        if let Ok(mut guard) = admission.lock() {
                            guard.stop();
                        }
                        startup_error = Some(err);
                        break;
                    }
                }
            }
            for handle in handles {
                handle.join().map_err(|_| PipelineError::WorkerPanicked)?;
            }
            if let Some(err) = startup_error {
                return Err(PipelineError::WorkerStartFailed(err));
            }
            Ok(())
        })?;
    }
    let admission = admission
        .into_inner()
        .map_err(|_| PipelineError::WorkerPanicked)?;
    if let Some(err) = admission.failure {
        return Err(err);
    }

    let total_output: u64 = items.iter().map(|item| input_size(item.target())).sum();
    let files =
        NonZeroUsize::new(items.len()).ok_or_else(|| PipelineError::EmptyOutput(PathBuf::new()))?;
    let input_bytes = NonZeroU64::new(total_input.max(1)).unwrap_or(NonZeroU64::MIN);
    let output_bytes = NonZeroU64::new(total_output.max(1)).unwrap_or(NonZeroU64::MIN);
    let worker_threads = NonZeroUsize::new(workers).unwrap_or(NonZeroUsize::MIN);
    let backend = if uses_nvenc {
        HardwareBackend::Gpu(GpuBackend::Nvenc)
    } else if uses_mediacodec {
        HardwareBackend::Gpu(GpuBackend::MediaCodec)
    } else {
        HardwareBackend::Cpu
    };
    let hardware_device = device
        .into_inner()
        .map_err(|_| PipelineError::WorkerPanicked)?;
    // Only files that actually dispatched a video decode contribute a path;
    // an audio-only copy has no video job and must not be reported as CPU decode.
    let executed = decoded_video
        .into_inner()
        .map_err(|_| PipelineError::WorkerPanicked)?;
    let decode_paths = VideoDecodePaths::from_modes(executed).unwrap_or(VideoDecodePaths::NoVideo);
    Ok(VideoTranscodeReport::new(
        files,
        frames.load(Ordering::Relaxed),
        input_bytes,
        output_bytes,
        started.elapsed(),
        worker_threads,
        backend,
        hardware_device,
        decode_paths,
    ))
}

#[cfg(all(test, not(feature = "mobile-99-hw")))]
#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
mod tests {
    use super::*;
    use crate::video_codecs::{Yuv420Frame, YuvColor};
    use crate::video_container::{ContainerMedia, mux_video};
    use fastconv_domain::{
        AnimationLoop, AudioBitrate, AudioChannels, AudioEncodeOptions, AudioInputFormat,
        AudioSampleRate, AudioStreamInfo, DomainError, ExternalAudioMode, ExternalAudioTrack,
        FrameExtractionPlan, FrameRange, FrameSelection, ImageExecutionMode, ImageOutputFormat,
        TargetVideoCodec, VideoAudioContainer, VideoBitrate, VideoContainerFormat, VideoQuality,
        VideoRateControl, VideoStreamInfo, VideoStreamKind,
    };
    use std::num::{NonZeroU16, NonZeroU32, NonZeroUsize};
    use std::process::{Command, ExitStatus, Stdio};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> Result<PathBuf, PipelineError> {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "fastconv-transcode-{label}-{}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(dir)
    }

    fn ogg_page(header_type: u8, granulepos: i64, lacing: &[u8], body: &[u8]) -> Vec<u8> {
        let mut page = Vec::new();
        page.extend_from_slice(b"OggS");
        page.push(0); // stream version
        page.push(header_type);
        page.extend_from_slice(&granulepos.to_le_bytes());
        page.extend_from_slice(&[0; 4]); // serial number
        page.extend_from_slice(&[0; 4]); // page sequence
        page.extend_from_slice(&[0; 4]); // CRC (not checked by the collector)
        page.push(u8::try_from(lacing.len()).unwrap_or(0));
        page.extend_from_slice(lacing);
        page.extend_from_slice(body);
        page
    }

    #[test]
    fn speed_scaled_shift_scales_and_guards_invalid_speeds() {
        assert_eq!(speed_scaled_shift(2_000_000, 0, 2.0), 1_000_000);
        assert_eq!(speed_scaled_shift(1_000_000, 0, 0.5), 2_000_000);
        assert_eq!(speed_scaled_shift(2_000_000, 500_000, 2.0), 750_000);
        assert_eq!(speed_scaled_shift(1_000_000, 0, f64::NAN), 0);
        assert_eq!(speed_scaled_shift(1_000_000, 0, f64::INFINITY), 0);
        assert_eq!(speed_scaled_shift(1_000_000, 0, 0.0), 0);
        assert_eq!(speed_scaled_shift(1_000_000, 0, -1.0), 0);
        assert_eq!(speed_scaled_shift(i64::MAX, 0, 0.5), i64::MAX);
        assert_eq!(speed_scaled_shift(i64::MIN, 0, 0.5), i64::MIN);
    }

    #[test]
    fn speed_scaled_video_lead_in_is_zero_only_with_a_trim() {
        // Trim + speed: the clock already rebases kept frames by their scaled
        // distance from the trim start, so the rebase here must stay zero.
        assert_eq!(speed_scaled_video_lead_in(1_000_000, 0, true, 2.0), 0);
        // Non-trim + speed: keep the shared-origin scaling unchanged.
        assert_eq!(
            speed_scaled_video_lead_in(2_000_000, 500_000, false, 2.0),
            750_000
        );
        // A trim-only path never reaches this helper; speed 1.0 is a no-op.
        assert_eq!(
            speed_scaled_video_lead_in(1_000_000, 0, false, 1.0),
            1_000_000
        );
    }

    #[test]
    fn cpu_trim_speed_keeps_the_first_frame_lead_in() {
        // Trim + speed: the CPU encoder zeroes its first packet, so the trim
        // clock's scaled first-frame offset must be restored on the rebase.
        assert_eq!(cpu_video_speed_lead_in(Some(500_000), true, 0), 500_000);
        // Non-trim + speed: the shared-origin scaled lead-in is unchanged,
        // even though the encoder also zeroes its first packet there.
        assert_eq!(
            cpu_video_speed_lead_in(Some(1_250_000), false, 250_000),
            250_000
        );
        // Sentinel PTS are not normalised by make_stream, so nothing is added.
        assert_eq!(
            cpu_video_speed_lead_in(Some(i64::from(i32::MIN)), true, 0),
            0
        );
        assert_eq!(cpu_video_speed_lead_in(None, true, 0), 0);
    }

    /// Synthetic filter whose two eligibility flags are independently set.
    struct SyncAudioFilter {
        supports: bool,
        active: bool,
    }

    impl AudioPcmFilter for SyncAudioFilter {
        type State = ();

        fn is_active(&self) -> bool {
            self.active
        }

        fn supports_speed_sync(&self) -> bool {
            self.supports
        }

        fn new_state(
            &self,
            _sample_rate: u32,
            _channels: u16,
            _speed_override: Option<f64>,
        ) -> Result<Self::State, PipelineError> {
            Ok(())
        }

        fn push(
            &self,
            _state: &mut Self::State,
            _pcm: &[f32],
            _out: &mut Vec<f32>,
        ) -> Result<(), PipelineError> {
            Ok(())
        }

        fn finish(
            &self,
            _state: &mut Self::State,
            _out: &mut Vec<f32>,
        ) -> Result<(), PipelineError> {
            Ok(())
        }
    }

    /// Conform-like temporal filter: speed is `target / source`, so it changes
    /// with the measured source rate.
    struct RateDependentTemporal {
        target: RationalFps,
    }

    impl VideoTemporalFilter for RateDependentTemporal {
        type State = ();

        fn new_state_for_fps(&self, _src_fps: RationalFps) -> Result<Self::State, PipelineError> {
            Ok(())
        }

        fn is_active(&self) -> bool {
            true
        }

        fn output_fps(&self, _src_fps: RationalFps) -> Result<RationalFps, PipelineError> {
            Ok(self.target)
        }

        fn effective_speed(&self, src_fps: RationalFps) -> Result<f64, PipelineError> {
            Ok(self.target.as_f64() / src_fps.as_f64())
        }

        fn next_frame(
            &self,
            _state: &mut Self::State,
            _pts_us: i64,
            _duration_us: u64,
        ) -> Result<TemporalEmission, PipelineError> {
            Ok(TemporalEmission::new(0, 1, self.target))
        }
    }

    #[test]
    fn kept_audio_rejects_out_of_range_retiming_speed() -> Result<(), PipelineError> {
        let src = RationalFps::new(30, 1)?;
        let eligible = SyncAudioFilter {
            supports: true,
            active: true,
        };
        // Conforming 30 fps to 1 fps implies 1/30x, below the filter's minimum.
        assert!(matches!(
            admit_kept_audio_timeline(&eligible, 1.0 / 30.0, Some(src), true, true),
            Err(PipelineError::TemporalFilterFailed { reason })
                if reason.contains("0.0625") && reason.contains("fps")
        ));
        // A conform job that drops all audio must not be restricted.
        admit_kept_audio_timeline(&eligible, 1.0 / 30.0, Some(src), false, true)?;
        admit_kept_audio_timeline(&eligible, SpeedFactor::MIN, Some(src), true, true)?;
        admit_kept_audio_timeline(&eligible, SpeedFactor::MAX, Some(src), true, true)?;
        admit_kept_audio_timeline(&eligible, 2.0, Some(src), true, true)?;
        Ok(())
    }

    #[test]
    fn admission_requires_active_and_speed_sync_filter() -> Result<(), PipelineError> {
        let src = RationalFps::new(30, 1)?;
        let inactive = SyncAudioFilter {
            supports: true,
            active: false,
        };
        assert!(matches!(
            admit_kept_audio_timeline(&inactive, 2.0, Some(src), true, true),
            Err(PipelineError::TemporalFilterFailed { .. })
        ));
        let unsupported = SyncAudioFilter {
            supports: false,
            active: true,
        };
        assert!(matches!(
            admit_kept_audio_timeline(&unsupported, 2.0, Some(src), true, true),
            Err(PipelineError::TemporalFilterFailed { .. })
        ));
        let eligible = SyncAudioFilter {
            supports: true,
            active: true,
        };
        assert!(audio_speed_sync_eligible(&eligible, true));
        assert!(!audio_speed_sync_eligible(&eligible, false));
        admit_kept_audio_timeline(&eligible, 2.0, Some(src), true, true)?;
        Ok(())
    }

    #[test]
    fn mixed_video_speeds_are_rejected_only_when_audio_survives() -> Result<(), PipelineError> {
        let temporal = RateDependentTemporal {
            target: RationalFps::new(30, 1)?,
        };
        let track = ContainerTrack {
            codec: VideoCodec::H264,
            width: None,
            height: None,
            channels: None,
            sample_rate: None,
            config: Vec::new(),
            timescale: US_TIMESCALE,
            presentation_edit: None,
            pcm_format: None,
        };
        let mut media = ContainerMedia::default();
        media.tracks.push(track.clone());
        media.tracks.push(track);
        for (index, step) in [33_333_i64, 50_000_i64].into_iter().enumerate() {
            for frame in 0..4_i64 {
                let pts = frame.saturating_mul(step);
                media.packets.push(ContainerPacket {
                    track: index,
                    pts,
                    dts: pts,
                    duration: u64::try_from(step).unwrap_or(u64::MAX),
                    keyframe: frame == 0,
                    data: Vec::new(),
                });
            }
        }
        let src = RationalFps::new(30, 1)?;
        assert!(check_video_clocks_for_kept_audio(&media, &temporal, src, false).is_ok());
        assert!(matches!(
            check_video_clocks_for_kept_audio(&media, &temporal, src, true),
            Err(PipelineError::TemporalFilterFailed { .. })
        ));
        Ok(())
    }

    #[test]
    fn edit_preroll_keyframe_does_not_break_visible_cadence() -> Result<(), PipelineError> {
        let edit = TrackPresentation {
            start_us: 200_000,
            duration_us: None,
        };
        let mut media = ContainerMedia::default();
        media.tracks.push(ContainerTrack {
            codec: VideoCodec::H264,
            width: None,
            height: None,
            channels: None,
            sample_rate: None,
            config: Vec::new(),
            timescale: US_TIMESCALE,
            presentation_edit: Some(edit),
            pcm_format: None,
        });
        // A preroll keyframe at 0 ms, then four uniform 25 fps visible frames.
        for pts in [0_i64, 200_000, 240_000, 280_000, 320_000] {
            media.packets.push(ContainerPacket {
                track: 0,
                pts,
                dts: pts,
                duration: 40_000,
                keyframe: pts == 0,
                data: Vec::new(),
            });
        }
        let packets: Vec<&ContainerPacket> = media.packets.iter().collect();
        let decode = select_packets_for_presentation_edit(Some(edit), &packets);
        assert_eq!(decode.len(), 5, "the preroll keyframe must stay decodable");
        let visible: Vec<&ContainerPacket> = decode
            .iter()
            .copied()
            .filter(|packet| packet.pts >= edit.start_us)
            .collect();
        assert_eq!(visible.len(), 4);
        assert!(!has_non_uniform_frame_durations(&visible));
        check_video_clocks_for_kept_audio(
            &media,
            &RateDependentTemporal {
                target: RationalFps::new(30, 1)?,
            },
            RationalFps::new(25, 1)?,
            true,
        )?;
        Ok(())
    }

    #[cfg(feature = "container-avi")]
    #[test]
    fn gapped_pcm_timeline_rewrite_is_rejected_before_workers() {
        let edit = TrackPresentation {
            start_us: 500_000,
            duration_us: Some(40_000),
        };
        let audio = AudioTrackAction::Encode(default_config(TargetAudioCodec::Opus));
        // 40 ms of mono S16 PCM: the second packet starts at 1 s, leaving the
        // edit window (0.50-0.54 s) entirely inside the hole.
        let data = vec![0_u8; 1_920 * 2];
        let mut media = ContainerMedia::default();
        media.tracks.push(ContainerTrack {
            codec: VideoCodec::Pcm,
            width: None,
            height: None,
            channels: Some(1),
            sample_rate: Some(48_000),
            config: Vec::new(),
            timescale: US_TIMESCALE,
            presentation_edit: Some(edit),
            pcm_format: Some(PcmFormat::S16Le),
        });
        for pts in [0_i64, 1_000_000] {
            media.packets.push(ContainerPacket {
                track: 0,
                pts,
                dts: pts,
                duration: 40_000,
                keyframe: true,
                data: data.clone(),
            });
        }
        assert!(matches!(
            reject_gapped_audio_rewrite(&media, audio, true, false),
            Err(PipelineError::TemporalFilterFailed { reason })
                if reason.contains("gapped audio")
        ));
        // A trim rewrites PCM by decoded frame index even without a speed
        // change or a presentation edit: the second packet at PTS 1 s would
        // otherwise be placed at 40 ms and the trim window would miss it.
        media.tracks[0].presentation_edit = None;
        assert!(matches!(
            reject_gapped_audio_rewrite(&media, audio, false, true),
            Err(PipelineError::TemporalFilterFailed { reason })
                if reason.contains("gapped audio")
        ));
        // Gapless sources, no rewrite, and dropped audio keep the old path.
        assert!(reject_gapped_audio_rewrite(&media, audio, true, false).is_ok());
        assert!(reject_gapped_audio_rewrite(&media, audio, false, false).is_ok());
        media.tracks[0].presentation_edit = Some(edit);
        assert!(reject_gapped_audio_rewrite(&media, AudioTrackAction::Drop, true, true).is_ok());
        media.packets[1].pts = 40_000;
        media.packets[1].dts = 40_000;
        assert!(reject_gapped_audio_rewrite(&media, audio, true, true).is_ok());
    }

    #[test]
    fn gapped_encoded_audio_trim_is_rejected_before_workers() {
        let audio = AudioTrackAction::Encode(default_config(TargetAudioCodec::Flac));
        let mut media = ContainerMedia::default();
        media.tracks.push(ContainerTrack {
            codec: VideoCodec::Flac,
            width: None,
            height: None,
            channels: Some(2),
            sample_rate: Some(48_000),
            config: Vec::new(),
            timescale: US_TIMESCALE,
            presentation_edit: None,
            pcm_format: None,
        });
        // Two 1-second FLAC packets at PTS 0 and 3 s: a --trim 3..4 selects the
        // second packet, but the decoder concatenates it at 1-2 s and the trim
        // finds nothing. Encoded tracks need the same preflight as PCM.
        for pts in [0_i64, 3_000_000] {
            media.packets.push(ContainerPacket {
                track: 0,
                pts,
                dts: pts,
                duration: 1_000_000,
                keyframe: true,
                data: vec![0_u8; 16],
            });
        }
        assert!(matches!(
            reject_gapped_audio_rewrite(&media, audio, false, true),
            Err(PipelineError::TemporalFilterFailed { reason })
                if reason.contains("gapped audio")
        ));
        // Without a rewrite the same track is legal.
        assert!(reject_gapped_audio_rewrite(&media, audio, false, false).is_ok());
        // Gapless encoded packets keep the old path.
        media.packets[1].pts = 1_000_000;
        media.packets[1].dts = 1_000_000;
        assert!(reject_gapped_audio_rewrite(&media, audio, false, true).is_ok());
    }

    #[test]
    fn variable_frame_durations_and_rate_dependence_are_detected() -> Result<(), PipelineError> {
        let packet = |pts: i64| ContainerPacket {
            track: 0,
            pts,
            dts: pts,
            duration: 1,
            keyframe: false,
            data: Vec::new(),
        };
        let uniform: Vec<ContainerPacket> = (0..4_i64)
            .map(|frame| packet(frame.saturating_mul(33_333)))
            .collect();
        assert!(!has_non_uniform_frame_durations(&uniform));
        let variable = vec![packet(0), packet(33_333), packet(233_333), packet(266_666)];
        assert!(has_non_uniform_frame_durations(&variable));
        assert!(speed_depends_on_source_fps(
            &RateDependentTemporal {
                target: RationalFps::new(30, 1)?,
            },
            RationalFps::new(30, 1)?
        )?);
        assert!(!speed_depends_on_source_fps(
            &CountingTemporalFilter {
                keep_every: 1,
                duplicates: 1,
                fps: RationalFps::new(30, 1)?,
            },
            RationalFps::new(30, 1)?
        )?);
        Ok(())
    }

    #[test]
    fn audio_visible_start_honors_presentation_edit() {
        let mut track = ContainerTrack {
            codec: VideoCodec::Aac,
            width: None,
            height: None,
            channels: Some(2),
            sample_rate: Some(48_000),
            config: Vec::new(),
            timescale: US_TIMESCALE,
            presentation_edit: None,
            pcm_format: None,
        };
        assert_eq!(audio_visible_start(&track, 1_000_000), 1_000_000);

        track.presentation_edit = Some(TrackPresentation {
            start_us: 300_000,
            duration_us: None,
        });
        assert_eq!(audio_visible_start(&track, 1_000_000), 1_000_000);

        track.presentation_edit = Some(TrackPresentation {
            start_us: 2_000_000,
            duration_us: None,
        });
        assert_eq!(audio_visible_start(&track, 1_000_000), 2_000_000);
    }

    #[test]
    fn ogg_collector_extracts_multi_segment_and_exact_255_packets()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut collector = OggPacketCollector::default();
        let body = vec![0x5A_u8; 255];
        // A packet whose length is an exact multiple of 255 ends with a zero
        // lacing byte, not with an implicit continuation.
        let page = ogg_page(0, 255, &[255, 0], &body);
        collector.push_bytes(&page)?;
        let packets = collector.drain();
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].data, body);
        assert_eq!(packets[0].granulepos, 255);
        assert!(!packets[0].eos_last);

        let body = vec![0x33_u8; 510];
        let page = ogg_page(0x04, 512, &[255, 255, 0], &body);
        collector.push_bytes(&page)?;
        let packets = collector.drain();
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].data, body);
        assert!(packets[0].eos_last);
        assert_eq!(packets[0].granulepos, 512);
        Ok(())
    }

    #[test]
    fn ogg_collector_reassembles_packets_across_pages() -> Result<(), Box<dyn std::error::Error>> {
        let mut collector = OggPacketCollector::default();
        let first = vec![0x11_u8; 255];
        collector.push_bytes(&ogg_page(0, -1, &[255], &first))?;
        assert!(collector.drain().is_empty());

        let tail = vec![0x22_u8; 4];
        let next = vec![0x33_u8; 255];
        let mut body = tail.clone();
        body.extend_from_slice(&next);
        collector.push_bytes(&ogg_page(0x01, 259, &[4, 255], &body))?;
        let packets = collector.drain();
        assert_eq!(packets.len(), 1);
        let mut expected = first.clone();
        expected.extend_from_slice(&tail);
        assert_eq!(packets[0].data, expected);
        assert_eq!(packets[0].granulepos, 259);

        let final_body = [0x44_u8; 1];
        collector.push_bytes(&ogg_page(0x01 | 0x04, 260, &[1], &final_body))?;
        let packets = collector.drain();
        assert_eq!(packets.len(), 1);
        let mut expected = next;
        expected.push(0x44);
        assert_eq!(packets[0].data, expected);
        assert!(packets[0].eos_last);
        assert_eq!(packets[0].granulepos, 260);
        Ok(())
    }

    #[test]
    fn ogg_collector_marks_only_last_packet_on_eos_page() -> Result<(), Box<dyn std::error::Error>>
    {
        let mut collector = OggPacketCollector::default();
        let body = [1_u8, 2, 3, 4];
        collector.push_bytes(&ogg_page(0x04, 1234, &[2, 2], &body))?;
        let packets = collector.drain();
        assert_eq!(packets.len(), 2);
        assert_eq!(packets[0].data, vec![1, 2]);
        assert!(!packets[0].eos_last);
        assert_eq!(packets[1].data, vec![3, 4]);
        assert!(packets[1].eos_last);
        assert_eq!(packets[1].granulepos, 1234);
        Ok(())
    }

    #[test]
    fn ogg_collector_rejects_invalid_capture_pattern() {
        let mut collector = OggPacketCollector::default();
        let mut page = ogg_page(0, 0, &[1], &[7]);
        page[0] = b'X';
        assert!(collector.push_bytes(&page).is_err());
    }

    fn frames(count: usize) -> Vec<Yuv420Frame> {
        (0..count)
            .map(|index| {
                let (w, h) = (64_usize, 48_usize);
                Yuv420Frame {
                    width: 64,
                    height: 48,
                    y: (0..w * h)
                        .map(|i| u8::try_from((i.saturating_add(index * 13)) % 251).unwrap_or(0))
                        .collect(),
                    u: vec![128_u8; (w / 2) * (h / 2)],
                    v: vec![118_u8; (w / 2) * (h / 2)],
                    pts_us: i64::try_from(index).unwrap_or(i64::MAX) * 20_000,
                    duration_us: 20_000,
                    color: YuvColor::default(),
                }
            })
            .collect()
    }

    // Synthetic test tone only: the f64-to-f32 narrowing is intentional here.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn sine(frames: usize, rate: u32, channels: u16) -> Vec<f32> {
        (0..frames * usize::from(channels))
            .map(|i| {
                let n = f64::from(u32::try_from(i).unwrap_or(0));
                let period = f64::from(rate) / 440.0;
                (n * std::f64::consts::TAU / period).sin() as f32 * 0.35
            })
            .collect()
    }

    fn default_config(codec: TargetAudioCodec) -> AudioEncodeConfig {
        AudioEncodeConfig::default_for(codec)
    }

    fn make_source_with_frames(
        path: &Path,
        format: VideoContainerFormat,
        video: VideoEncodeMode,
        audio: TargetAudioCodec,
        frame_count: usize,
    ) -> Result<(), PipelineError> {
        let video_frames = frames(frame_count);
        let encoded = encode_video_cpu(path, &video_frames, video, 0)?;
        let samples = sine(1_920, 48_000, 2);
        let (audio_track, mut audio_packets) =
            encode_audio_track(path, &samples, 48_000, 2, audio, default_config(audio))?;
        for packet in &mut audio_packets {
            packet.track = 1;
        }
        let media = ContainerMedia {
            tracks: vec![encoded.track, audio_track],
            packets: encoded.packets.into_iter().chain(audio_packets).collect(),
        };
        let file = File::create(path).map_err(|source| PipelineError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        mux_video(&file, path, format, &media)?;
        drop(file);
        Ok(())
    }

    fn make_source(
        path: &Path,
        format: VideoContainerFormat,
        video: VideoEncodeMode,
        audio: TargetAudioCodec,
    ) -> Result<(), PipelineError> {
        make_source_with_frames(path, format, video, audio, 4)
    }

    fn streams(
        path: &Path,
        format: VideoContainerFormat,
    ) -> Result<Vec<fastconv_domain::VideoStreamInfo>, PipelineError> {
        let media = demux_video(path, format)?;
        Ok(media
            .tracks
            .iter()
            .map(|track| {
                fastconv_domain::VideoStreamInfo::new(
                    track.codec,
                    if track.codec.is_video() {
                        VideoStreamKind::Video
                    } else {
                        VideoStreamKind::Audio
                    },
                    track.width.map(u32::from),
                    track.height.map(u32::from),
                    track.channels,
                    track.sample_rate,
                    1,
                    US_TIMESCALE,
                    None,
                    None,
                )
            })
            .collect())
    }

    fn transcode(
        source: &Path,
        target: &Path,
        input: VideoContainerFormat,
        output: VideoContainerFormat,
        video: VideoTrackAction,
        audio: AudioTrackAction,
    ) -> Result<VideoTranscodeReport, PipelineError> {
        let plan = VideoTranscodePlan::new(
            vec![
                VideoTranscodeItem::new(
                    source.to_path_buf(),
                    target.to_path_buf(),
                    input,
                    output,
                    streams(source, input)?,
                    video,
                    audio,
                    fastconv_domain::VideoDecodeMode::Cpu,
                )
                .map_err(|err| PipelineError::RemuxFailed {
                    path: target.to_path_buf(),
                    reason: err.to_string(),
                })?,
            ],
            NonZeroUsize::MIN,
        )
        .map_err(|err| PipelineError::RemuxFailed {
            path: target.to_path_buf(),
            reason: err.to_string(),
        })?;
        execute_video_transcode_batch(&plan)
    }

    #[cfg(feature = "container-avi")]
    #[test]
    fn mjpeg_transcodes_from_h264_with_audio() -> Result<(), PipelineError> {
        let dir = temp_dir("mjpeg-transcode-from")?;
        let mjpeg_mode = VideoEncodeMode::CpuMjpeg {
            quality: VideoQuality::DEFAULT,
        };

        // H.264/AAC -> MJPEG in each supported container, with audio copied.
        let h264_source = dir.join("h264-source.mkv");
        make_source(
            &h264_source,
            VideoContainerFormat::Mkv,
            VideoEncodeMode::CpuH264 {
                rate_control: VideoRateControl::DEFAULT,
            },
            TargetAudioCodec::Aac,
        )?;
        for (ext, format) in [
            ("avi", VideoContainerFormat::Avi),
            ("mov", VideoContainerFormat::Mov),
            ("mkv", VideoContainerFormat::Mkv),
        ] {
            let target = dir.join(format!("mjpeg-out.{ext}"));
            transcode(
                &h264_source,
                &target,
                VideoContainerFormat::Mkv,
                format,
                VideoTrackAction::Encode(mjpeg_mode),
                AudioTrackAction::Copy,
            )?;
            assert_output(&target, format, VideoCodec::Mjpeg, VideoCodec::Aac)?;
            let media = demux_video(&target, format)?;
            let packets: Vec<ContainerPacket> = media
                .packets
                .iter()
                .filter(|packet| media.tracks[packet.track].codec == VideoCodec::Mjpeg)
                .cloned()
                .collect();
            assert!(
                packets
                    .iter()
                    .all(|packet| packet.keyframe && packet.dts == packet.pts)
            );
            let decoded = decode_video_track(&target, &media.tracks[0], &packets)?;
            assert_eq!(decoded.len(), 4, "MJPEG frames must decode in {format}");
        }
        Ok(())
    }

    #[cfg(feature = "container-avi")]
    #[test]
    fn mjpeg_transcodes_to_other_codecs() -> Result<(), PipelineError> {
        let dir = temp_dir("mjpeg-transcode-to")?;
        let mjpeg_mode = VideoEncodeMode::CpuMjpeg {
            quality: VideoQuality::DEFAULT,
        };
        // MJPEG -> H.264/VP9 (audio copied) and -> GIF/WebP (audio dropped).
        let mjpeg_source = dir.join("mjpeg-source.avi");
        make_source(
            &mjpeg_source,
            VideoContainerFormat::Avi,
            mjpeg_mode,
            TargetAudioCodec::Aac,
        )?;
        for (label, ext, format, mode, expected, copy_audio) in [
            (
                "h264",
                "mkv",
                VideoContainerFormat::Mkv,
                VideoEncodeMode::CpuH264 {
                    rate_control: VideoRateControl::DEFAULT,
                },
                VideoCodec::H264,
                true,
            ),
            (
                "vp9",
                "webm",
                VideoContainerFormat::Webm,
                VideoEncodeMode::CpuVp9 {
                    rate_control: VideoRateControl::DEFAULT,
                },
                VideoCodec::Vp9,
                true,
            ),
            (
                "gif",
                "gif",
                VideoContainerFormat::Gif,
                VideoEncodeMode::CpuGif {
                    quality: VideoQuality::DEFAULT,
                },
                VideoCodec::Gif,
                false,
            ),
            (
                "webp",
                "webp",
                VideoContainerFormat::Webp,
                VideoEncodeMode::CpuWebp {
                    quality: VideoQuality::DEFAULT,
                },
                VideoCodec::Webp,
                false,
            ),
        ] {
            let target = dir.join(format!("{label}-from-mjpeg.{ext}"));
            // WebM cannot carry AAC, so that hop transcodes audio to Opus.
            let audio = if format == VideoContainerFormat::Webm {
                AudioTrackAction::Encode(default_config(TargetAudioCodec::Opus))
            } else if copy_audio {
                AudioTrackAction::Copy
            } else {
                AudioTrackAction::Drop
            };
            transcode(
                &mjpeg_source,
                &target,
                VideoContainerFormat::Avi,
                format,
                VideoTrackAction::Encode(mode),
                audio,
            )?;
            let media = demux_video(&target, format)?;
            assert_eq!(media.tracks[0].codec, expected, "{label} output codec");
            if copy_audio || format == VideoContainerFormat::Webm {
                let audio_codec = if format == VideoContainerFormat::Webm {
                    VideoCodec::Opus
                } else {
                    VideoCodec::Aac
                };
                assert_output(&target, format, expected, audio_codec)?;
            }
        }
        Ok(())
    }

    fn assert_output(
        path: &Path,
        format: VideoContainerFormat,
        video: VideoCodec,
        audio: VideoCodec,
    ) -> Result<(), PipelineError> {
        let media = demux_video(path, format)?;
        assert_eq!(media.tracks.len(), 2, "track count for {}", path.display());
        assert_eq!(media.tracks[0].codec, video, "video codec");
        assert_eq!(media.tracks[1].codec, audio, "audio codec");
        let video_packets = media.packets.iter().filter(|p| p.track == 0).count();
        let audio_packets = media.packets.iter().filter(|p| p.track == 1).count();
        assert!(
            video_packets >= 4,
            "expected video frames, got {video_packets}"
        );
        assert!(audio_packets > 0, "expected audio packets");
        Ok(())
    }

    // Non-empty PCM/packet assertions document successful codec roundtrips.
    #[allow(clippy::assert_is_empty)]
    #[test]
    fn encodes_all_three_audio_codecs() -> Result<(), PipelineError> {
        let dir = temp_dir("audio-codecs")?;
        let samples = sine(4_800, 48_000, 2);
        for codec in [
            TargetAudioCodec::Aac,
            TargetAudioCodec::Opus,
            TargetAudioCodec::Mp3,
        ] {
            let (track, packets) = encode_audio_track(
                &dir.join("x"),
                &samples,
                48_000,
                2,
                codec,
                default_config(codec),
            )?;
            assert_eq!(track.codec, codec.as_video_codec());
            assert!(!packets.is_empty());
            let (decoded, rate, channels) =
                decode_audio_track_pcm(&dir.join("x"), &track, &packets)?;
            assert!(!decoded.is_empty());
            assert!(rate > 0);
            assert_eq!(channels, 2);
        }
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[test]
    fn mp4_h264_aac_to_webm_vp9_opus() -> Result<(), PipelineError> {
        let dir = temp_dir("mp4-webm")?;
        let mp4 = dir.join("in.mp4");
        let webm = dir.join("out.webm");
        make_source(
            &mp4,
            VideoContainerFormat::Mp4,
            VideoEncodeMode::CpuH264 {
                rate_control: fastconv_domain::VideoRateControl::DEFAULT,
            },
            TargetAudioCodec::Aac,
        )?;
        let report = transcode(
            &mp4,
            &webm,
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Webm,
            VideoTrackAction::Encode(VideoEncodeMode::CpuVp9 {
                rate_control: fastconv_domain::VideoRateControl::DEFAULT,
            }),
            AudioTrackAction::Encode(default_config(TargetAudioCodec::Opus)),
        )?;
        assert_eq!(report.files_converted().get(), 1);
        assert_eq!(report.frames_processed(), 4);
        assert_eq!(report.decode_paths(), VideoDecodePaths::Cpu);
        assert_eq!(report.decode_path(), "cpu");
        assert_output(
            &webm,
            VideoContainerFormat::Webm,
            VideoCodec::Vp9,
            VideoCodec::Opus,
        )?;
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[test]
    fn aac_and_opus_sources_transcode_to_vorbis_mkv_and_webm() -> Result<(), PipelineError> {
        let dir = temp_dir("to-vorbis")?;
        let mp4 = dir.join("aac.mp4");
        let webm = dir.join("opus.webm");
        let out_mkv = dir.join("vorbis.mkv");
        let out_webm = dir.join("vorbis.webm");
        make_source(
            &mp4,
            VideoContainerFormat::Mp4,
            VideoEncodeMode::CpuH264 {
                rate_control: fastconv_domain::VideoRateControl::DEFAULT,
            },
            TargetAudioCodec::Aac,
        )?;
        make_source(
            &webm,
            VideoContainerFormat::Webm,
            VideoEncodeMode::CpuVp9 {
                rate_control: fastconv_domain::VideoRateControl::DEFAULT,
            },
            TargetAudioCodec::Opus,
        )?;

        transcode(
            &mp4,
            &out_mkv,
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Mkv,
            VideoTrackAction::Encode(VideoEncodeMode::CpuH264 {
                rate_control: fastconv_domain::VideoRateControl::DEFAULT,
            }),
            AudioTrackAction::Encode(default_config(TargetAudioCodec::Vorbis)),
        )?;
        assert_output(
            &out_mkv,
            VideoContainerFormat::Mkv,
            VideoCodec::H264,
            VideoCodec::Vorbis,
        )?;

        transcode(
            &webm,
            &out_webm,
            VideoContainerFormat::Webm,
            VideoContainerFormat::Webm,
            VideoTrackAction::Copy,
            AudioTrackAction::Encode(default_config(TargetAudioCodec::Vorbis)),
        )?;
        assert_output(
            &out_webm,
            VideoContainerFormat::Webm,
            VideoCodec::Vp9,
            VideoCodec::Vorbis,
        )?;
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[test]
    fn vorbis_source_transcodes_to_aac_opus_and_vorbis() -> Result<(), PipelineError> {
        let dir = temp_dir("from-vorbis")?;
        let mkv = dir.join("in.mkv");
        make_source(
            &mkv,
            VideoContainerFormat::Mkv,
            VideoEncodeMode::CpuH264 {
                rate_control: fastconv_domain::VideoRateControl::DEFAULT,
            },
            TargetAudioCodec::Vorbis,
        )?;
        let cases = [
            (
                "out.mp4",
                VideoContainerFormat::Mp4,
                VideoTrackAction::Encode(VideoEncodeMode::CpuH264 {
                    rate_control: fastconv_domain::VideoRateControl::DEFAULT,
                }),
                TargetAudioCodec::Aac,
                VideoCodec::H264,
                VideoCodec::Aac,
            ),
            (
                "out.webm",
                VideoContainerFormat::Webm,
                VideoTrackAction::Encode(VideoEncodeMode::CpuVp9 {
                    rate_control: fastconv_domain::VideoRateControl::DEFAULT,
                }),
                TargetAudioCodec::Opus,
                VideoCodec::Vp9,
                VideoCodec::Opus,
            ),
            (
                "out2.mkv",
                VideoContainerFormat::Mkv,
                VideoTrackAction::Copy,
                TargetAudioCodec::Vorbis,
                VideoCodec::H264,
                VideoCodec::Vorbis,
            ),
        ];
        for (name, format, video, audio, video_codec, audio_codec) in cases {
            let target = dir.join(name);
            transcode(
                &mkv,
                &target,
                VideoContainerFormat::Mkv,
                format,
                video,
                AudioTrackAction::Encode(default_config(audio)),
            )?;
            assert_output(&target, format, video_codec, audio_codec)?;
        }
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[test]
    fn vorbis_options_set_rate_channels_and_bitrate() -> Result<(), PipelineError> {
        let dir = temp_dir("vorbis-options")?;
        let source = dir.join("in.mkv");
        let target = dir.join("out.mkv");
        make_source(
            &source,
            VideoContainerFormat::Mkv,
            VideoEncodeMode::CpuH264 {
                rate_control: fastconv_domain::VideoRateControl::DEFAULT,
            },
            TargetAudioCodec::Aac,
        )?;
        let config = audio_config(TargetAudioCodec::Vorbis, 128_000, 44_100, 1)?;
        transcode(
            &source,
            &target,
            VideoContainerFormat::Mkv,
            VideoContainerFormat::Mkv,
            VideoTrackAction::Copy,
            AudioTrackAction::Encode(config),
        )?;
        let media = demux_video(&target, VideoContainerFormat::Mkv)?;
        let audio = media
            .tracks
            .iter()
            .find(|track| track.codec == VideoCodec::Vorbis)
            .ok_or_else(|| decode_error(&target, "Vorbis track missing after transcode"))?;
        assert_eq!(audio.sample_rate, Some(44_100));
        assert_eq!(audio.channels, Some(1));
        let (ident, _, _) = unpack_xiph_laced_vorbis_headers(&audio.config).map_err(|reason| {
            decode_error(
                &target,
                format!("invalid Vorbis CodecPrivate in output: {reason}"),
            )
        })?;
        let (ident_channels, ident_rate, _, _) =
            vorbis_ident_info(ident).map_err(|reason| decode_error(&target, reason))?;
        assert_eq!(ident_channels, 1);
        assert_eq!(ident_rate, 44_100);
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[test]
    fn vorbis_bitrate_option_changes_encoded_size() -> Result<(), PipelineError> {
        let dir = temp_dir("vorbis-bitrate")?;
        let samples = sine(9_600, 44_100, 2);
        let encoded_bytes = |bps: u32| -> Result<u64, PipelineError> {
            let (track, packets) = encode_audio_track(
                &dir.join("x"),
                &samples,
                44_100,
                2,
                TargetAudioCodec::Vorbis,
                audio_config(TargetAudioCodec::Vorbis, bps, 44_100, 2)?,
            )?;
            assert_eq!(track.codec, VideoCodec::Vorbis);
            Ok(packets
                .iter()
                .map(|packet| u64::try_from(packet.data.len()).unwrap_or(u64::MAX))
                .sum())
        };
        // `fc-vorbis` ABR steps stay well below the domain's 512 kbps
        // ceiling resolution at 44.1 kHz stereo; the size ordering is what matters.
        let low = encoded_bytes(64_000)?;
        let high = encoded_bytes(192_000)?;
        assert!(
            low > 0 && high > low,
            "expected higher bitrate to emit more bytes: {low} vs {high}"
        );
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[test]
    fn vorbis_track_decodes_back_to_pcm() -> Result<(), PipelineError> {
        let dir = temp_dir("vorbis-roundtrip")?;
        let path = dir.join("x");
        let samples = sine(4_800, 48_000, 2);
        let (track, packets) = encode_audio_track(
            &path,
            &samples,
            48_000,
            2,
            TargetAudioCodec::Vorbis,
            default_config(TargetAudioCodec::Vorbis),
        )?;
        let (decoded, rate, channels) = decode_audio_track_pcm(&path, &track, &packets)?;
        assert_ne!(decoded.len(), 0);
        assert_eq!(rate, 48_000);
        assert_eq!(channels, 2);
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[cfg(feature = "container-avi")]
    #[test]
    fn webm_vp9_opus_to_avi_h264_mp3() -> Result<(), PipelineError> {
        let dir = temp_dir("webm-avi")?;
        let webm = dir.join("in.webm");
        let avi = dir.join("out.avi");
        make_source(
            &webm,
            VideoContainerFormat::Webm,
            VideoEncodeMode::CpuVp9 {
                rate_control: fastconv_domain::VideoRateControl::DEFAULT,
            },
            TargetAudioCodec::Opus,
        )?;
        transcode(
            &webm,
            &avi,
            VideoContainerFormat::Webm,
            VideoContainerFormat::Avi,
            VideoTrackAction::Encode(VideoEncodeMode::CpuH264 {
                rate_control: fastconv_domain::VideoRateControl::DEFAULT,
            }),
            AudioTrackAction::Encode(default_config(TargetAudioCodec::Mp3)),
        )?;
        assert_output(
            &avi,
            VideoContainerFormat::Avi,
            VideoCodec::H264,
            VideoCodec::Mp3,
        )?;
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[cfg(all(feature = "container-avi", feature = "container-mpegts"))]
    #[test]
    fn avi_h264_mp3_to_ts_av1_aac() -> Result<(), PipelineError> {
        let dir = temp_dir("avi-ts")?;
        let avi = dir.join("in.avi");
        let ts = dir.join("out.ts");
        make_source(
            &avi,
            VideoContainerFormat::Avi,
            VideoEncodeMode::CpuH264 {
                rate_control: fastconv_domain::VideoRateControl::DEFAULT,
            },
            TargetAudioCodec::Mp3,
        )?;
        transcode(
            &avi,
            &ts,
            VideoContainerFormat::Avi,
            VideoContainerFormat::Ts,
            VideoTrackAction::Encode(VideoEncodeMode::CpuAv1 {
                rate_control: fastconv_domain::VideoRateControl::DEFAULT,
            }),
            AudioTrackAction::Encode(default_config(TargetAudioCodec::Aac)),
        )?;
        assert_output(
            &ts,
            VideoContainerFormat::Ts,
            VideoCodec::Av1,
            VideoCodec::Aac,
        )?;
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[cfg(feature = "container-mpegts")]
    #[test]
    fn ts_av1_aac_to_mov_copy_video_mp3_audio() -> Result<(), PipelineError> {
        let dir = temp_dir("ts-mov")?;
        let ts = dir.join("in.ts");
        let mov = dir.join("out.mov");
        make_source(
            &ts,
            VideoContainerFormat::Ts,
            VideoEncodeMode::CpuAv1 {
                rate_control: fastconv_domain::VideoRateControl::DEFAULT,
            },
            TargetAudioCodec::Aac,
        )?;
        transcode(
            &ts,
            &mov,
            VideoContainerFormat::Ts,
            VideoContainerFormat::Mov,
            VideoTrackAction::Copy,
            AudioTrackAction::Encode(default_config(TargetAudioCodec::Mp3)),
        )?;
        assert_output(
            &mov,
            VideoContainerFormat::Mov,
            VideoCodec::Av1,
            VideoCodec::Mp3,
        )?;
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[test]
    fn streaming_aac_emits_packets_before_finish() -> Result<(), PipelineError> {
        let samples = sine(20_000, 48_000, 2);
        let (mut encoder, _) = StreamingAudioEncoder::start(
            TargetAudioCodec::Aac,
            2,
            48_000,
            default_config(TargetAudioCodec::Aac),
        )?;
        let packets = encoder.push(&samples)?;
        assert!(
            !packets.is_empty(),
            "streaming AAC must emit packets before finish so the bounded queue bounds memory"
        );
        assert!(packets.iter().all(|packet| packet.duration > 0));
        Ok(())
    }

    #[test]
    fn streaming_mp3_tag_packet_stays_off_timeline() -> Result<(), PipelineError> {
        // The held Info/LAME tag frame is metadata: it must carry zero
        // duration and must not shift the first audio packet off pts 0
        // (at tiny bitrates the bumped tag frame previously did both).
        let samples = sine(48_000, 48_000, 2);
        let (mut encoder, _) = StreamingAudioEncoder::start(
            TargetAudioCodec::Mp3,
            2,
            48_000,
            default_config(TargetAudioCodec::Mp3),
        )?;
        let pushed = encoder.push(&samples)?;
        let finished = encoder.finish(false)?;
        assert!(!pushed.is_empty(), "audio packets expected from push");
        assert_eq!(pushed[0].pts, 0, "first audio packet starts at 0");
        assert!(
            pushed.iter().all(|packet| packet.duration > 0),
            "audio packets keep positive durations"
        );
        // finish() emits the held tag placeholder first.
        let tag = &finished[0];
        assert_eq!(tag.pts, 0);
        assert_eq!(tag.duration, 0, "tag frame stays off the timeline");
        Ok(())
    }

    #[test]
    fn decode_order_sort_puts_zero_duration_tag_before_same_dts_audio() {
        // Arrival order at the final sort: audio0 (emitted during push),
        // then the held MP3 tag (released at finish), then the rest. Both
        // share DTS 0; the tag must sort first so decoders initialize
        // gapless trimming before any audio sample.
        let packet = |dts: i64, duration: u64, tag: u8| ContainerPacket {
            track: 1,
            pts: dts,
            dts,
            duration,
            keyframe: true,
            data: vec![tag],
        };
        let mut packets = vec![
            packet(0, 24_000, 1),
            packet(0, 0, 9),
            packet(24_000, 24_000, 2),
        ];
        sort_packets_decode_order(&mut packets);
        let order: Vec<u8> = packets.iter().map(|p| p.data[0]).collect();
        assert_eq!(order, vec![9, 1, 2], "tag, then audio in DTS order");
    }

    #[test]
    fn streaming_vorbis_accepts_a_push_larger_than_one_encoded_block() -> Result<(), PipelineError>
    {
        // A resample+remix step can hand over more than the old decoded-frame
        // cap in one push; it must be split, not rejected.
        let channels = 6_u16;
        let frames = VORBIS_FRAME_SAMPLE_CAP / usize::from(channels) + VORBIS_CHUNK_FRAMES;
        let samples = sine(frames, 48_000, channels);
        assert!(samples.len() > VORBIS_FRAME_SAMPLE_CAP);
        let (mut encoder, _) = StreamingAudioEncoder::start(
            TargetAudioCodec::Vorbis,
            channels,
            48_000,
            default_config(TargetAudioCodec::Vorbis),
        )?;
        let packets = encoder.push(&samples)?;
        assert!(
            !packets.is_empty(),
            "streaming Vorbis must emit packets from a multi-block push"
        );
        assert!(packets.iter().all(|packet| packet.duration > 0));
        Ok(())
    }

    #[test]
    fn resamples_the_whole_track_in_blocks() -> Result<(), PipelineError> {
        let samples = sine(8_000, 44_100, 2);
        let out = resample_interleaved(&samples, 2, 44_100, 48_000)?;
        let expected = 8_000_u64
            .saturating_mul(48_000)
            .saturating_div(44_100)
            .saturating_mul(2);
        assert_eq!(out.len(), usize::try_from(expected).unwrap_or(usize::MAX));
        assert!(out.iter().any(|sample| sample.abs() > 0.01));
        Ok(())
    }

    #[test]
    fn streaming_resampler_rejects_output_above_the_scratch_remainder() -> Result<(), PipelineError>
    {
        let channels = 2_usize;
        // Size a budget just above the admitted working set, then push several
        // blocks: the accumulated output must be rejected before reservation
        // instead of overshooting the remaining byte budget.
        let probe = StreamingResampler::new(channels, channels, 44_100, 48_000, usize::MAX)?;
        let block = probe.chunk_in.max(1);
        let budget = probe
            .working_set_bytes()
            .saturating_add(block.saturating_mul(channels).saturating_mul(4));
        drop(probe);
        let mut streaming = StreamingResampler::new(channels, channels, 44_100, 48_000, budget)?;
        let samples = vec![0.25_f32; block.saturating_mul(4).saturating_mul(channels)];
        let err = streaming.push(&samples);
        assert!(
            matches!(
                &err,
                Err(PipelineError::EncodeFailed { reason, .. })
                    if reason.contains("scratch budget")
            ),
            "expected a scratch-budget error, got {err:?}"
        );
        Ok(())
    }

    /// The finish drain must stream bounded blocks: with a budget that
    /// admits each push slice but cannot hold the aggregate delayed tail in
    /// one buffer, `finish` still succeeds block by block.
    #[test]
    fn streaming_resampler_finish_drains_tail_in_bounded_blocks() -> Result<(), PipelineError> {
        let channels = 2_usize;
        // Upsampling stretches the engine delay over several output hops:
        // after full blocks plus a partial final block, the aggregate tail
        // (delay backlog + partial hop) exceeds one output hop — and the
        // whole per-push allowance — while each block still fits.
        let probe = StreamingResampler::new(channels, channels, 8_000, 48_000, usize::MAX)?;
        let (chunk_in, chunk_out) = (probe.chunk_in, probe.chunk_out);
        // Budget admits the engine, staging and one predicted push slice,
        // with a small margin over the working set.
        let predicted_slice = (2 * chunk_out + 2) * channels * 4;
        let budget = probe
            .working_set_bytes()
            .saturating_add(predicted_slice)
            .saturating_add(8192);
        drop(probe);
        let mut streaming = StreamingResampler::new(channels, channels, 8_000, 48_000, budget)?;
        let mut pushed = streaming.push(&ramp(chunk_in, channels))?;
        pushed.extend(streaming.push(&ramp(chunk_in, channels))?);
        let partial = chunk_in - 1;
        pushed.extend(streaming.push(&ramp(partial, channels))?);
        let expected_frames = expected_resampled_frames(2 * chunk_in + partial, 8_000, 48_000);
        let tail_samples = expected_frames
            .saturating_mul(channels)
            .saturating_sub(pushed.len());
        assert!(
            tail_samples > streaming.max_output_samples,
            "premise: aggregate tail {tail_samples} samples must exceed one \
             push allowance of {} samples (chunk_out={chunk_out})",
            streaming.max_output_samples
        );
        let mut blocks: Vec<usize> = Vec::new();
        let mut drained = pushed;
        streaming.finish(&mut |samples| {
            blocks.push(samples.len());
            drained.extend_from_slice(samples);
            Ok(())
        })?;
        assert!(
            blocks.len() >= 2,
            "tail must arrive in multiple bounded blocks, got {blocks:?}"
        );
        assert!(
            blocks.iter().all(|len| *len <= chunk_out * channels),
            "every drain block must fit one output hop, got {blocks:?}"
        );
        assert_eq!(drained.len(), expected_frames * channels);
        Ok(())
    }

    /// Synthetic expanding filter: declares a fixed workspace and a peak
    /// output bound far above one input chunk (slowdown + finish flush).
    struct ExpandingFilter;

    impl AudioPcmFilter for ExpandingFilter {
        type State = ();

        fn is_active(&self) -> bool {
            true
        }

        fn scratch_bytes_upper_bound(&self, _sample_rate: u32, _channels: u16) -> usize {
            1 << 20
        }

        fn peak_output_upper_bound_frames(
            &self,
            input_frames: usize,
            _channels: u16,
            _speed_override: Option<f64>,
        ) -> usize {
            (input_frames * 16).max(100_000)
        }

        fn new_state(
            &self,
            _sample_rate: u32,
            _channels: u16,
            _speed_override: Option<f64>,
        ) -> Result<Self::State, PipelineError> {
            Ok(())
        }

        fn push(
            &self,
            _state: &mut Self::State,
            _pcm: &[f32],
            _out: &mut Vec<f32>,
        ) -> Result<(), PipelineError> {
            Ok(())
        }

        fn finish(
            &self,
            _state: &mut Self::State,
            _out: &mut Vec<f32>,
        ) -> Result<(), PipelineError> {
            Ok(())
        }
    }

    #[test]
    fn audio_filter_reserve_charges_caller_output_buffer() -> Result<(), PipelineError> {
        let filter = ExpandingFilter;
        let channels = 2_u16;
        let (reserve, cap_samples) =
            audio_filter_scratch_reserve(&filter, 48_000, channels, 1.0, usize::MAX)?;
        // Peak frames = max(4096*16, 100_000) = 100_000; the caller buffer
        // is charged at twice its peak length (push-growth capacity).
        assert_eq!(cap_samples, 100_000 * usize::from(channels));
        assert_eq!(
            reserve,
            (1 << 20) + 2 * cap_samples * std::mem::size_of::<f32>()
        );
        let err = audio_filter_scratch_reserve(&filter, 48_000, channels, 1.0, reserve - 1);
        assert!(
            matches!(&err, Err(PipelineError::AudioFilterFailed { .. })),
            "a budget below the reserve must be rejected, got {err:?}"
        );
        Ok(())
    }

    #[test]
    fn streaming_resampler_tail_matches_whole_track_frame_count() -> Result<(), PipelineError> {
        // A final partial block just past a block boundary must not extend the
        // audio timeline beyond the whole-track resampler's exact frame count.
        let input_frames = 209_920_usize;
        let samples = vec![0.25_f32; input_frames.saturating_mul(2)];
        let mut streaming = StreamingResampler::new(2, 2, 44_100, 48_000, usize::MAX)?;
        let mut out = streaming.push(&samples)?;
        out.extend(finish_collected(&mut streaming)?);
        let expected = usize::try_from(
            u64::try_from(input_frames)
                .unwrap_or(u64::MAX)
                .saturating_mul(48_000)
                .saturating_div(44_100)
                .saturating_mul(2),
        )
        .unwrap_or(usize::MAX);
        assert_eq!(out.len(), expected);
        assert_eq!(
            resample_interleaved(&samples, 2, 44_100, 48_000)?.len(),
            expected
        );
        Ok(())
    }

    fn expected_resampled_frames(input_frames: usize, from: u32, to: u32) -> usize {
        usize::try_from(
            u64::try_from(input_frames)
                .unwrap_or(u64::MAX)
                .saturating_mul(u64::from(to))
                / u64::from(from),
        )
        .unwrap_or(usize::MAX)
    }

    fn ramp(frames: usize, channels: usize) -> Vec<f32> {
        (0..frames.saturating_mul(channels))
            .map(|index| {
                let step = i16::try_from(index % 997).unwrap_or(0);
                f32::from(step) / 997.0_f32 - 0.5_f32
            })
            .collect()
    }

    /// Collects the streaming drain into one buffer (test-only accumulation;
    /// production hands each block straight to the encoder).
    fn finish_collected(resampler: &mut StreamingResampler) -> Result<Vec<f32>, PipelineError> {
        let mut out = Vec::new();
        resampler.finish(&mut |samples| {
            out.extend_from_slice(samples);
            Ok(())
        })?;
        Ok(out)
    }

    /// Feeds the clip in caller-controlled chunk sizes so staging boundaries
    /// never line up with the resampler block by accident.
    fn stream_resampled(
        samples: &[f32],
        channels: usize,
        from: u32,
        to: u32,
        push_frames: &[usize],
    ) -> Result<Vec<f32>, PipelineError> {
        let mut resampler = StreamingResampler::new(channels, channels, from, to, usize::MAX)?;
        let total_frames = samples.len() / channels.max(1);
        let mut out = Vec::new();
        let mut offset = 0_usize;
        for &frames in push_frames {
            let count = frames.min(total_frames.saturating_sub(offset));
            let start = offset.saturating_mul(channels);
            let end = start.saturating_add(count.saturating_mul(channels));
            if let Some(chunk) = samples.get(start..end) {
                out.extend(resampler.push(chunk)?);
            }
            offset = offset.saturating_add(count);
        }
        if let Some(chunk) = samples.get(offset.saturating_mul(channels)..) {
            out.extend(resampler.push(chunk)?);
        }
        out.extend(finish_collected(&mut resampler)?);
        Ok(out)
    }

    #[test]
    fn resampling_same_rate_is_a_passthrough() -> Result<(), PipelineError> {
        let samples = ramp(2_000, 2);
        assert_eq!(resample_interleaved(&samples, 2, 48_000, 48_000)?, samples);
        let mut streaming = StreamingResampler::new(2, 2, 48_000, 48_000, usize::MAX)?;
        // The same-rate path charges its passthrough + remix buffers once:
        // a budget below one slice plus the remix block is rejected at
        // admission, while exactly that budget admits and pushes a slice.
        assert!(StreamingResampler::new(2, 2, 48_000, 48_000, 1024).is_err());
        let tight_budget = (AUDIO_PCM_CHUNK_FRAMES * 2 + AUDIO_PCM_CHUNK_FRAMES * 2) * 4;
        let mut tight = StreamingResampler::new(2, 2, 48_000, 48_000, tight_budget)?;
        let slice = ramp(AUDIO_PCM_CHUNK_FRAMES, 2);
        assert_eq!(tight.push(&slice)?, slice);
        // The reported working set must equal the admitted footprint, or
        // the downstream filter allowance would be sized from a larger
        // figure than admission charged (mono exposes the gap widest).
        assert_eq!(tight.working_set_bytes(), tight_budget);
        let mono_budget = (AUDIO_PCM_CHUNK_FRAMES + AUDIO_PCM_CHUNK_FRAMES) * 4;
        let mono = StreamingResampler::new(1, 1, 48_000, 48_000, mono_budget)?;
        assert_eq!(mono.working_set_bytes(), mono_budget);
        let mut out = streaming.push(&samples[..100])?;
        out.extend(streaming.push(&samples[100..])?);
        out.extend(finish_collected(&mut streaming)?);
        assert_eq!(out, samples);
        Ok(())
    }

    #[test]
    fn resampling_zero_sample_input_is_empty() -> Result<(), PipelineError> {
        for channels in [1_usize, 2, 6] {
            assert_eq!(
                resample_interleaved(&[], channels, 44_100, 48_000)?,
                Vec::<f32>::new(),
                "empty whole-track input must stay empty"
            );
            let mut streaming =
                StreamingResampler::new(channels, channels, 44_100, 48_000, usize::MAX)?;
            assert_eq!(streaming.push(&[])?, Vec::<f32>::new());
            assert_eq!(
                finish_collected(&mut streaming)?,
                Vec::<f32>::new(),
                "empty streamed input must stay empty"
            );
        }
        Ok(())
    }

    #[test]
    fn resampling_short_input_below_one_chunk_matches_whole_track() -> Result<(), PipelineError> {
        for channels in [1_usize, 2, 3, 6] {
            let frames = 137_usize;
            let samples = ramp(frames, channels);
            let whole = resample_interleaved(&samples, channels, 44_100, 48_000)?;
            let streamed = stream_resampled(&samples, channels, 44_100, 48_000, &[frames])?;
            assert_eq!(
                whole.len(),
                expected_resampled_frames(frames, 44_100, 48_000) * channels
            );
            assert_eq!(streamed, whole, "channels={channels}");
        }
        Ok(())
    }

    #[test]
    fn resampling_partial_final_block_has_exact_frame_count() -> Result<(), PipelineError> {
        let chunk = Fft::<f32>::new(44_100, 48_000, 1024, 2, FixedSync::Both)
            .map_err(|err| encode_error(Path::new("resampler"), err.to_string()))?
            .input_frames_next();
        assert!(chunk > 1, "resampler must have a usable input block");
        for frames in [
            chunk - 1,
            chunk,
            chunk + 1,
            chunk.saturating_mul(2),
            chunk.saturating_mul(2).saturating_add(137),
        ] {
            let samples = ramp(frames, 2);
            let whole = resample_interleaved(&samples, 2, 44_100, 48_000)?;
            let streamed = stream_resampled(
                &samples,
                2,
                44_100,
                48_000,
                &[chunk + 1, chunk.saturating_sub(1), 7],
            )?;
            assert_eq!(
                whole.len(),
                expected_resampled_frames(frames, 44_100, 48_000) * 2,
                "frames={frames}"
            );
            assert_eq!(streamed, whole, "frames={frames}");
        }
        Ok(())
    }

    #[test]
    fn resampling_multichannel_streaming_matches_whole_track() -> Result<(), PipelineError> {
        for channels in [1_usize, 2, 3, 5, 6, 8] {
            let frames = 5_000_usize;
            let samples = ramp(frames, channels);
            let whole = resample_interleaved(&samples, channels, 48_000, 44_100)?;
            let streamed =
                stream_resampled(&samples, channels, 48_000, 44_100, &[1, 997, 2_048, 13])?;
            assert_eq!(
                whole.len(),
                expected_resampled_frames(frames, 48_000, 44_100) * channels
            );
            assert_eq!(streamed, whole, "channels={channels}");
        }
        Ok(())
    }

    #[test]
    fn resampling_trims_startup_delay_from_the_front() -> Result<(), PipelineError> {
        let frames = 4_000_usize;
        let mut samples = vec![0.0_f32; frames];
        samples[0] = 1.0;
        let out = resample_interleaved(&samples, 1, 48_000, 96_000)?;
        assert_eq!(out.len(), frames * 2);
        let peak = out
            .iter()
            .enumerate()
            .max_by(|(_, left), (_, right)| left.abs().total_cmp(&right.abs()))
            .map_or(0, |(index, _)| index);
        assert!(
            peak < 64,
            "impulse peak landed at frame {peak}; the resampler delay was not trimmed"
        );
        Ok(())
    }

    #[test]
    fn resampling_rejects_invalid_configuration() {
        assert!(resample_interleaved(&[0.0], 0, 44_100, 48_000).is_err());
        assert!(resample_interleaved(&[0.0], 2, 0, 48_000).is_err());
        assert!(resample_interleaved(&[0.0], 2, 44_100, 0).is_err());
        assert!(StreamingResampler::new(0, 0, 44_100, 48_000, usize::MAX).is_err());
        assert!(StreamingResampler::new(2, 2, 0, 48_000, usize::MAX).is_err());
        assert!(StreamingResampler::new(2, 2, 44_100, 0, usize::MAX).is_err());
    }

    #[test]
    fn pcm_decode_budget_tracks_live_samples_not_cumulative_throughput() -> Result<(), PipelineError>
    {
        let path = Path::new("pcm-budget");
        // Just before `emit_ready` drains, `chunk` holds one block and the
        // incoming slice holds another. Repeat for longer than a 48 kHz stereo
        // stream needs to cross 1 GiB cumulatively (~46 minutes); the cap must
        // stay bounded because every handed-off block left `chunk`.
        let live: Vec<f32> = vec![0.0; AUDIO_PCM_CHUNK_FRAMES * 2];
        let incoming = u64::try_from(live.len()).unwrap_or(u64::MAX);
        let slices = 46_u64
            .saturating_mul(60)
            .saturating_mul(48_000)
            .div_ceil(u64::try_from(AUDIO_PCM_CHUNK_FRAMES).unwrap_or(1));
        for _ in 0..slices {
            enforce_live_pcm_budget(path, &live, incoming)?;
        }
        assert!(
            enforce_live_pcm_budget(path, &[], u64::MAX).is_err(),
            "a genuinely oversized live slice must still be rejected"
        );
        Ok(())
    }

    // Non-empty PCM assertion documents the successful decode roundtrip.
    #[allow(clippy::assert_is_empty)]
    #[test]
    fn opus_tail_trims_to_the_input_duration() -> Result<(), PipelineError> {
        let dir = temp_dir("opus-tail")?;
        let samples = sine(1_000, 48_000, 2);
        let (track, packets) = encode_audio_track(
            &dir.join("x"),
            &samples,
            48_000,
            2,
            TargetAudioCodec::Opus,
            default_config(TargetAudioCodec::Opus),
        )?;
        assert!(
            packets.len() >= 2,
            "the encoder delay needs a padded packet"
        );
        let last = &packets[packets.len() - 1];
        assert!(last.duration > 0 && last.duration <= 20_000);
        assert_eq!(
            last.pts,
            20_000_i64 * i64::try_from(packets.len() - 1).unwrap_or(1)
        );
        let (decoded, _, _) = decode_audio_track_pcm(&dir.join("x"), &track, &packets)?;
        assert!(!decoded.is_empty());
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[test]
    fn rebase_copied_and_encoded_tracks_on_one_timeline() {
        let packet = |track: usize, start: i64, index: i64| ContainerPacket {
            track,
            pts: start.saturating_add(index.saturating_mul(20_000)),
            dts: start.saturating_add(index.saturating_mul(20_000)),
            duration: 20_000,
            keyframe: index == 0,
            data: Vec::new(),
        };
        let video_start = 1_000_000_i64;
        let audio_start = 250_000_i64;
        let mut audio = vec![packet(1, audio_start, 0), packet(1, audio_start, 1)];
        let source_video = vec![packet(0, video_start, 0), packet(0, video_start, 1)];
        let origin = audio
            .iter()
            .chain(source_video.iter())
            .map(|p| p.dts)
            .min()
            .unwrap_or(0);
        assert_eq!(origin, audio_start);

        rebase_source_packets(&mut audio, origin);
        let mut nvenc_video = source_video.clone();
        rebase_source_packets(&mut nvenc_video, origin);
        let mut cpu_video = vec![packet(0, 0, 0), packet(0, 0, 1)];
        rebase_encoded_packets(&mut cpu_video, video_start, origin);

        assert_eq!(audio[0].pts, 0);
        assert_eq!(audio[0].dts, 0);
        assert_eq!(nvenc_video[0].pts, 750_000);
        assert_eq!(cpu_video[0].pts, 750_000);
        assert_eq!(cpu_video[0].pts - audio[0].pts, 750_000);
        assert_eq!(cpu_video[1].pts, nvenc_video[1].pts);
    }

    #[test]
    fn temporal_edit_start_rebases_from_the_shared_origin() {
        // The clock sees file-relative source PTS and the edit only gates
        // visibility, so a 40 ms edit lead survives the file-origin rebase
        // without adding the absolute edit timestamp twice.
        let packet = |pts: i64| ContainerPacket {
            track: 0,
            pts,
            dts: pts,
            duration: 20_000,
            keyframe: true,
            data: Vec::new(),
        };
        let video_start = 1_000_000_i64;
        let edit_start = 1_040_000_i64;
        let origin = video_start;
        let mut temporal_video = vec![packet(0)];
        rebase_encoded_packets(&mut temporal_video, edit_start, origin);
        assert_eq!(temporal_video[0].pts, 40_000);
        assert_eq!(temporal_video[0].dts, 40_000);

        // A zero-origin edit keeps the established video_start rebase.
        let mut plain_video = vec![packet(0)];
        rebase_encoded_packets(&mut plain_video, video_start, origin);
        assert_eq!(plain_video[0].pts, 0);
    }

    #[test]
    fn temporal_unity_speed_rebase_removes_only_the_shared_origin() {
        let packet = |pts: i64| ContainerPacket {
            track: 0,
            pts,
            dts: pts,
            duration: 20_000,
            keyframe: true,
            data: Vec::new(),
        };
        let origin = 1_000_000_i64;
        let first_visible_absolute = 1_250_000_i64;
        // The clock emits dense file-relative PTS, so the absolute lead-in
        // minus the shared origin is the only offset applied to the packets.
        let mut packets = vec![packet(0), packet(20_000)];
        rebase_encoded_packets(&mut packets, first_visible_absolute, origin);
        assert_eq!(packets[0].pts, 250_000);
        assert_eq!(packets[1].pts, 270_000);
        // A trim clock is already trim-relative and needs no offset at all.
        let mut trimmed = vec![packet(0)];
        rebase_encoded_packets(&mut trimmed, 0, 0);
        assert_eq!(trimmed[0].pts, 0);
    }

    #[test]
    fn temporal_first_visible_pts_carries_leading_gap() {
        let packet = |pts: i64| ContainerPacket {
            track: 0,
            pts,
            dts: pts,
            duration: 20_000,
            keyframe: true,
            data: Vec::new(),
        };
        // Edit at 0 ms but video starts at 800 ms: the first visible frame is
        // at 800 ms and its offset must survive the rebase origin.
        let edit = Some(TrackPresentation {
            start_us: 0,
            duration_us: None,
        });
        let packets = vec![packet(800_000), packet(820_000), packet(840_000)];
        assert_eq!(
            temporal_first_visible_pts(edit, &packets, 0),
            800_000,
            "leading gap must survive the rebase origin"
        );
        // No edit: fall back to the track origin.
        assert_eq!(temporal_first_visible_pts(None, &packets, 750_000), 750_000);
        // Edit trims exactly to the first visible frame: offset equals edit start.
        let edit = Some(TrackPresentation {
            start_us: 40_000,
            duration_us: None,
        });
        let packets = vec![packet(0), packet(40_000), packet(60_000)];
        assert_eq!(temporal_first_visible_pts(edit, &packets, 0), 40_000);
        // Nothing visible: fall back.
        let edit = Some(TrackPresentation {
            start_us: 900_000,
            duration_us: None,
        });
        assert_eq!(temporal_first_visible_pts(edit, &packets, 5_000), 5_000);
    }

    #[test]
    fn temporal_first_visible_pts_uses_presentation_order_with_b_frames() {
        let packet = |pts: i64| ContainerPacket {
            track: 0,
            pts,
            dts: pts,
            duration: 40_000,
            keyframe: false,
            data: Vec::new(),
        };
        // B-frame reorder: decode order is [0, 120, 40, 80] ms, but the
        // decoder releases pictures in presentation order, so the clock
        // origin is 40 ms, not the 120 ms packet first visible in decode order.
        let edit = Some(TrackPresentation {
            start_us: 40_000,
            duration_us: None,
        });
        let packets = vec![packet(0), packet(120_000), packet(40_000), packet(80_000)];
        assert_eq!(temporal_first_visible_pts(edit, &packets, 0), 40_000);
        // A bounded edit still anchors on the earliest visible PTS.
        let edit = Some(TrackPresentation {
            start_us: 40_000,
            duration_us: Some(60_000),
        });
        assert_eq!(temporal_first_visible_pts(edit, &packets, 0), 40_000);
    }

    #[test]
    fn temporal_b_frame_reorder_rebases_from_earliest_visible_pts() {
        let packet = |pts: i64| ContainerPacket {
            track: 0,
            pts,
            dts: pts,
            duration: 40_000,
            keyframe: false,
            data: Vec::new(),
        };
        // Decode-order packets with B-frame reordering; the clock output is
        // rebased to zero from the 40 ms picture, the earliest visible one.
        let edit = Some(TrackPresentation {
            start_us: 40_000,
            duration_us: None,
        });
        let packets = vec![packet(0), packet(120_000), packet(40_000), packet(80_000)];
        let encoded_origin = temporal_first_visible_pts(edit, &packets, 0);
        assert_eq!(encoded_origin, 40_000);
        let mut temporal_video = vec![packet(0)];
        rebase_encoded_packets(&mut temporal_video, encoded_origin, 0);
        assert_eq!(temporal_video[0].pts, 40_000);
        assert_eq!(temporal_video[0].dts, 40_000);
    }

    #[test]
    fn temporal_leading_gap_rebases_from_first_visible_frame() {
        let packet = |pts: i64| ContainerPacket {
            track: 0,
            pts,
            dts: pts,
            duration: 20_000,
            keyframe: true,
            data: Vec::new(),
        };
        // Encoded packets start at zero (clock-rebased). Edit at 0 ms, first
        // visible frame at 800 ms, shared origin at 0 ms (copied audio). Rebase
        // from the first visible source position so video lands at 800 ms,
        // aligned with audio, instead of collapsing onto it at 0 ms.
        let edit = Some(TrackPresentation {
            start_us: 0,
            duration_us: None,
        });
        let packets = vec![packet(800_000), packet(820_000), packet(840_000)];
        let origin = 0;
        let encoded_origin = temporal_first_visible_pts(edit, &packets, 0);
        assert_eq!(encoded_origin, 800_000);
        let mut temporal_video = vec![packet(0)];
        rebase_encoded_packets(&mut temporal_video, encoded_origin, origin);
        assert_eq!(temporal_video[0].pts, 800_000);
        assert_eq!(temporal_video[0].dts, 800_000);
    }

    #[test]
    fn temporal_clock_pts_uses_only_the_file_origin() {
        let source_pts = 1_000_000_i64;
        let origin = 600_000_i64;
        // Inactive clocks keep raw source PTS: the caller's single rebase
        // applies the origin exactly once.
        assert_eq!(temporal_clock_pts(source_pts, origin, false), source_pts);
        // Active clocks compare raw source PTS minus the shared file origin,
        // never an edit-relative timestamp.
        assert_eq!(temporal_clock_pts(source_pts, origin, true), 400_000);
        // First visible frame of an edit at the file origin reaches the clock
        // at zero rather than at minus the origin.
        assert_eq!(temporal_clock_pts(1_000_000, 1_000_000, true), 0);
    }

    #[test]
    fn trimmed_video_lead_in_is_relative_to_trim_start() -> Result<(), PipelineError> {
        let packet = |pts: i64| ContainerPacket {
            track: 0,
            pts,
            dts: pts,
            duration: 20_000,
            keyframe: true,
            data: Vec::new(),
        };
        let trim = TrimRange::parse("1..4").map_err(|err| PipelineError::TemporalFilterFailed {
            reason: err.to_string(),
        })?;
        // Source at 5 s, file origin 5 s, trim start 1 s (source 6 s): the
        // clock already rebases these frames to the trim start, so adding the
        // absolute track start would shift the trimmed video by 5 s.
        let packets = vec![packet(5_000_000), packet(6_000_000), packet(7_000_000)];
        assert_eq!(
            temporal_video_origin(None, &packets, 5_000_000, Some(trim), 5_000_000),
            0
        );
        // A genuine lead-in after the trim start is retained.
        let late = vec![packet(7_000_000), packet(7_020_000)];
        assert_eq!(
            temporal_video_origin(None, &late, 7_000_000, Some(trim), 5_000_000),
            1_000_000
        );
        // Non-trimmed video still rebases from the first visible source PTS.
        assert_eq!(
            temporal_video_origin(None, &late, 7_000_000, None, 5_000_000),
            7_000_000
        );
        Ok(())
    }

    #[test]
    fn audio_trim_lead_in_keeps_retained_samples_in_place() -> Result<(), PipelineError> {
        let trim = TrimRange::parse("1..4").map_err(|err| PipelineError::TemporalFilterFailed {
            reason: err.to_string(),
        })?;
        // A track starting at the trim start needs no shift.
        assert_eq!(audio_trim_lead_in(1_000_000, trim, 1.0), 0);
        // A track whose first retained sample is 1 s after the trim start must
        // be shifted by that second, and by half a second at 2x playback.
        assert_eq!(audio_trim_lead_in(2_000_000, trim, 1.0), 1_000_000);
        assert_eq!(audio_trim_lead_in(2_000_000, trim, 2.0), 500_000);
        // Audio before the trim start contributes no lead-in.
        assert_eq!(audio_trim_lead_in(0, trim, 1.0), 0);
        Ok(())
    }

    #[test]
    fn sub_sample_edit_start_uses_the_first_surviving_sample_grid() -> Result<(), PipelineError> {
        let track = ContainerTrack {
            codec: VideoCodec::Pcm,
            width: None,
            height: None,
            channels: Some(1),
            sample_rate: Some(48_000),
            config: Vec::new(),
            timescale: US_TIMESCALE,
            // A 10 µs edit hides sample 0 (0 µs); the first survivor is
            // sample 1 at 20 µs on the floor-rounded grid.
            presentation_edit: Some(TrackPresentation {
                start_us: 10,
                duration_us: None,
            }),
            pcm_format: Some(PcmFormat::S16Le),
        };
        assert_eq!(audio_first_visible_sample_pts(&track, 0, 0), 20);
        assert_eq!(audio_trim_sample_pts(1, 48_000, 0), 20);
        assert_eq!(audio_trim_sample_pts(2, 48_000, 0), 41);
        assert_eq!(audio_trim_sample_pts(3, 48_000, 0), 62);
        // The trim must select the 41 µs sample, not the 62 µs one it would
        // pick if the selector restarted its clock at the 10 µs edit start.
        let trim = TrimRange::parse("0.000035..0.000060").map_err(|err| {
            PipelineError::TemporalFilterFailed {
                reason: err.to_string(),
            }
        })?;
        assert!(!trim.contains(audio_trim_sample_pts(1, 48_000, 0)));
        assert!(trim.contains(audio_trim_sample_pts(2, 48_000, 0)));
        assert!(!trim.contains(audio_trim_sample_pts(3, 48_000, 0)));
        // A trim starting before the edit leads with the surviving sample,
        // not with the sub-sample edit boundary.
        let early =
            TrimRange::parse("0..1").map_err(|err| PipelineError::TemporalFilterFailed {
                reason: err.to_string(),
            })?;
        assert_eq!(
            audio_trim_lead_in(audio_first_visible_sample_pts(&track, 0, 0), early, 1.0),
            20
        );
        Ok(())
    }

    #[test]
    fn cancellation_wins_over_an_empty_audio_trim() -> Result<(), PipelineError> {
        struct TrimPassthrough {
            trim: TrimRange,
        }
        impl AudioPcmFilter for TrimPassthrough {
            type State = ();

            fn is_active(&self) -> bool {
                true
            }

            fn trim(&self) -> Option<TrimRange> {
                Some(self.trim)
            }

            fn new_state(
                &self,
                _sample_rate: u32,
                _channels: u16,
                _speed_override: Option<f64>,
            ) -> Result<Self::State, PipelineError> {
                Ok(())
            }

            fn push(
                &self,
                _state: &mut Self::State,
                pcm: &[f32],
                out: &mut Vec<f32>,
            ) -> Result<(), PipelineError> {
                out.extend_from_slice(pcm);
                Ok(())
            }

            fn finish(
                &self,
                _state: &mut Self::State,
                _out: &mut Vec<f32>,
            ) -> Result<(), PipelineError> {
                Ok(())
            }
        }

        let dir = temp_dir("cancelled-audio-trim")?;
        let path = dir.join("x");
        let trim = TrimRange::parse("1..2").map_err(|err| PipelineError::TemporalFilterFailed {
            reason: err.to_string(),
        })?;
        let cancelled = AtomicBool::new(true);
        let (audio_tx, _audio_rx) = mpsc::sync_channel::<AudioWorkerEvent>(4);
        let noop = crate::observer::NoopObserver;
        let ctx = AudioStreamContext {
            new_index: 0,
            rebase: None,
            constant_opus_tail: false,
            cancelled: &cancelled,
            audio_tx: &audio_tx,
            observer: &noop,
        };
        let result = transcode_pcm_audio_stream(
            &path,
            TargetAudioCodec::Opus,
            default_config(TargetAudioCodec::Opus),
            None,
            &ctx,
            |emit| emit(&sine(64, 48_000, 1), 48_000, 1, 0),
            &TrimPassthrough { trim },
            fastconv_domain::ResourceBudget::desktop_default().max_scratch_bytes_usize(),
            1.0,
            0,
        );
        assert!(
            result.is_ok(),
            "a cancelled worker must not replace the original video error with an empty-trim error"
        );
        drop(audio_tx);
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[test]
    fn copies_timed_text_with_the_packet_copy_path() -> Result<(), PipelineError> {
        let dir = temp_dir("timed-text")?;
        let target = dir.join("out.mov");
        let track = ContainerTrack {
            codec: VideoCodec::TimedText,
            width: None,
            height: None,
            channels: None,
            sample_rate: None,
            config: Vec::new(),
            timescale: US_TIMESCALE,
            presentation_edit: None,
            pcm_format: None,
        };
        let packets = vec![ContainerPacket {
            track: 0,
            pts: 1_000_000,
            dts: 1_000_000,
            duration: 500_000,
            keyframe: true,
            data: b"hello".to_vec(),
        }];
        let mut tracks = vec![None];
        let mut out = Vec::new();
        copy_track(
            &track,
            packets,
            0,
            None,
            &target,
            &mut tracks,
            &mut out,
            None::<&crate::observer::ThrottledProgress<'_, crate::observer::NoopObserver>>,
            &AtomicU64::new(0),
        )?;
        assert_eq!(tracks.len(), 1);
        assert_eq!(
            tracks[0].as_ref().map(|track| track.codec),
            Some(VideoCodec::TimedText)
        );
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].data, b"hello".to_vec());
        assert_eq!(out[0].pts, 1_000_000);
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[test]
    fn staging_name_is_short_and_cleans_up_after_a_failed_commit() -> Result<(), PipelineError> {
        let dir = temp_dir("staging")?;
        let long_target = dir.join(format!("{}.mov", "a".repeat(255)));
        let long_staging = StagingTarget::create_with_handle(&long_target, 3)?;
        let long_temp = long_staging.path().to_path_buf();
        let name = long_temp.file_name().and_then(|n| n.to_str()).unwrap_or("");
        assert!(long_temp.starts_with(&dir));
        assert!(name.len() < 64);
        drop(long_staging);
        assert!(!long_temp.exists());

        let target = dir.join("out.mov");
        let staging = StagingTarget::create_with_handle(&target, 4)?;
        let temp = staging.path().to_path_buf();
        {
            let _file = staging.file()?;
        }
        fs::create_dir(&target).map_err(|source| PipelineError::Io {
            path: target.clone(),
            source,
        })?;
        assert!(staging.commit().is_err());
        assert!(!temp.exists());

        fs::remove_dir(&target).map_err(|source| PipelineError::Io {
            path: target.clone(),
            source,
        })?;
        let staging = StagingTarget::create_with_handle(&target, 5)?;
        staging.commit()?;
        assert!(target.is_file());
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[test]
    fn batch_admission_stops_claiming_after_worker_and_startup_failures() {
        let mut admission = BatchAdmission::default();
        assert_eq!(admission.claim(), Some(0));
        assert_eq!(admission.claim(), Some(1));
        let error = |reason: &str| PipelineError::RemuxFailed {
            path: PathBuf::from("failed.mp4"),
            reason: reason.to_owned(),
        };
        admission.fail(error("first"));
        // A later failure must not overwrite the first, and neither failure
        // may let another worker claim the next item.
        admission.fail(error("second"));
        assert_eq!(admission.claim(), None);
        assert_eq!(admission.next, 2);
        assert!(matches!(
            admission.failure,
            Some(PipelineError::RemuxFailed { ref reason, .. }) if reason == "first"
        ));

        let mut admission = BatchAdmission::default();
        assert_eq!(admission.claim(), Some(0));
        admission.stop(); // spawn failure, no worker error to report
        assert_eq!(admission.claim(), None);
        assert!(admission.failure.is_none());
    }

    #[test]
    fn drift_free_aac_and_mp3_timestamps_stay_accurate_over_long_streams() {
        for rate in [44_100_u32, 48_000] {
            for frame_samples in [1_024_u64, 1_152] {
                let mut worst_error = 0_i128;
                for index in 0..100_000_u64 {
                    let offset = index.saturating_mul(frame_samples);
                    let pts = i128::from(sample_pts_us(offset, rate));
                    let exact = offset.saturating_mul(1_000_000) / u64::from(rate);
                    let error = (pts - i128::from(exact)).abs();
                    worst_error = worst_error.max(error);
                }
                assert!(
                    worst_error <= 1,
                    "drift at {rate} Hz / {frame_samples} samples: {worst_error} us"
                );
            }
        }
    }

    #[test]
    fn streaming_audio_worker_preserves_av_sync_offset_and_track_order() -> Result<(), PipelineError>
    {
        let dir = temp_dir("av-sync")?;
        let source = dir.join("in.webm");
        let target = dir.join("out.webm");
        make_source(
            &source,
            VideoContainerFormat::Webm,
            VideoEncodeMode::CpuVp9 {
                rate_control: fastconv_domain::VideoRateControl::DEFAULT,
            },
            TargetAudioCodec::Opus,
        )?;
        let mut media = demux_video(&source, VideoContainerFormat::Webm)?;
        for packet in &mut media.packets {
            let shift = if packet.track == 0 {
                1_000_000
            } else {
                250_000
            };
            packet.pts = packet.pts.saturating_add(shift);
            packet.dts = packet.dts.saturating_add(shift);
        }
        let file = File::create(&source).map_err(|err| PipelineError::Io {
            path: source.clone(),
            source: err,
        })?;
        mux_video(&file, &source, VideoContainerFormat::Webm, &media)?;
        drop(file);

        transcode(
            &source,
            &target,
            VideoContainerFormat::Webm,
            VideoContainerFormat::Webm,
            VideoTrackAction::Encode(VideoEncodeMode::CpuVp9 {
                rate_control: fastconv_domain::VideoRateControl::DEFAULT,
            }),
            AudioTrackAction::Encode(default_config(TargetAudioCodec::Opus)),
        )?;
        let out = demux_video(&target, VideoContainerFormat::Webm)?;
        assert_eq!(out.tracks.len(), 2);
        assert_eq!(out.tracks[0].codec, VideoCodec::Vp9);
        assert_eq!(out.tracks[1].codec, VideoCodec::Opus);
        let video_start = out
            .packets
            .iter()
            .filter(|packet| packet.track == 0)
            .map(|packet| packet.pts)
            .min();
        let audio_start = out
            .packets
            .iter()
            .filter(|packet| packet.track == 1)
            .map(|packet| packet.pts)
            .min();
        assert_eq!(audio_start, Some(0));
        assert_eq!(video_start, Some(750_000));
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[test]
    fn audio_worker_resamples_streaming_without_drift() -> Result<(), PipelineError> {
        let dir = temp_dir("stream-resample")?;
        let source = dir.join("in.mp4");
        let target = dir.join("out.webm");
        let samples = sine(4_800, 44_100, 2);
        let (track, packets) = encode_audio_track(
            &source,
            &samples,
            44_100,
            2,
            TargetAudioCodec::Aac,
            default_config(TargetAudioCodec::Aac),
        )?;
        let media = ContainerMedia {
            tracks: vec![track],
            packets,
        };
        let file = File::create(&source).map_err(|err| PipelineError::Io {
            path: source.clone(),
            source: err,
        })?;
        mux_video(&file, &source, VideoContainerFormat::Mp4, &media)?;
        drop(file);

        transcode(
            &source,
            &target,
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Webm,
            VideoTrackAction::Copy,
            AudioTrackAction::Encode(default_config(TargetAudioCodec::Opus)),
        )?;
        let out = demux_video(&target, VideoContainerFormat::Webm)?;
        assert_eq!(out.tracks.len(), 1);
        assert_eq!(out.tracks[0].codec, VideoCodec::Opus);
        assert_eq!(out.tracks[0].sample_rate, Some(OPUS_RATE));
        let (decoded, rate, channels) =
            decode_audio_track_pcm(&target, &out.tracks[0], &out.packets)?;
        assert_eq!(rate, OPUS_RATE);
        assert_eq!(channels, 2);
        assert!(
            decoded.len() > 4_000 * 2 && decoded.len() < 8_000 * 2,
            "unexpected decoded length {}",
            decoded.len()
        );
        assert!(decoded.iter().any(|sample| sample.abs() > 0.01));
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[test]
    fn audio_only_copy_reports_no_video_decode_path() -> Result<(), PipelineError> {
        let dir = temp_dir("audio-only-decode-path")?;
        let source = dir.join("in.mp4");
        let target = dir.join("out.mp4");
        let (track, packets) = encode_audio_track(
            &source,
            &sine(4_800, 44_100, 2),
            44_100,
            2,
            TargetAudioCodec::Aac,
            default_config(TargetAudioCodec::Aac),
        )?;
        let media = ContainerMedia {
            tracks: vec![track],
            packets,
        };
        let file = File::create(&source).map_err(|err| PipelineError::Io {
            path: source.clone(),
            source: err,
        })?;
        mux_video(&file, &source, VideoContainerFormat::Mp4, &media)?;
        drop(file);

        let plan = VideoTranscodePlan::new(
            vec![
                VideoTranscodeItem::new(
                    source.clone(),
                    target.clone(),
                    VideoContainerFormat::Mp4,
                    VideoContainerFormat::Mp4,
                    streams(&source, VideoContainerFormat::Mp4)?,
                    VideoTrackAction::Copy,
                    AudioTrackAction::Copy,
                    VideoDecodeMode::Cpu,
                )
                .map_err(|err| PipelineError::RemuxFailed {
                    path: target.clone(),
                    reason: err.to_string(),
                })?,
            ],
            NonZeroUsize::MIN,
        )
        .map_err(|err| PipelineError::RemuxFailed {
            path: target.clone(),
            reason: err.to_string(),
        })?;
        let report = execute_video_transcode_batch(&plan)?;
        assert_eq!(report.decode_paths(), VideoDecodePaths::NoVideo);
        assert_eq!(report.decode_path(), "no video decoded");
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    const AUDIO_ERROR_CHILD_ENV: &str = "FASTCONV_AUDIO_ERROR_TEST_CHILD";
    const AUDIO_ERROR_SENTINEL_ENV: &str = "FASTCONV_AUDIO_ERROR_TEST_SENTINEL";

    fn read_child_log(log_path: &Path) -> String {
        match fs::read_to_string(log_path) {
            Ok(log) => log,
            Err(err) => format!("<child log unreadable: {err}>"),
        }
    }

    /// Runs the real assertions in-process in the child test binary. The
    /// sentinel is the child's proof that this exact test actually executed:
    /// libtest exits 0 even when `--exact` matches zero tests.
    fn run_audio_error_test_body() -> Result<(), PipelineError> {
        let dir = temp_dir("audio-error")?;
        let source = dir.join("in.mp4");
        let target = dir.join("out.mp4");
        let video = frames(4);
        let encoded = encode_video_cpu(
            &source,
            &video,
            VideoEncodeMode::CpuH264 {
                rate_control: fastconv_domain::VideoRateControl::DEFAULT,
            },
            0,
        )?;
        // Five channels are legal AAC but illegal Opus: the worker fails when
        // it initializes the target encoder from the first decoded chunk.
        let samples = sine(1_920, 48_000, 5);
        let (mut audio_track, mut audio_packets) = encode_audio_track(
            &source,
            &samples,
            48_000,
            5,
            TargetAudioCodec::Aac,
            default_config(TargetAudioCodec::Aac),
        )?;
        audio_track.channels = Some(5);
        for packet in &mut audio_packets {
            packet.track = 1;
        }
        let media = ContainerMedia {
            tracks: vec![encoded.track, audio_track],
            packets: encoded.packets.into_iter().chain(audio_packets).collect(),
        };
        let file = File::create(&source).map_err(|err| PipelineError::Io {
            path: source.clone(),
            source: err,
        })?;
        mux_video(&file, &source, VideoContainerFormat::Mp4, &media)?;
        drop(file);

        let result = transcode(
            &source,
            &target,
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Mp4,
            VideoTrackAction::Encode(VideoEncodeMode::CpuH264 {
                rate_control: fastconv_domain::VideoRateControl::DEFAULT,
            }),
            AudioTrackAction::Encode(default_config(TargetAudioCodec::Opus)),
        );
        assert!(result.is_err(), "unsupported channel count must fail");
        assert!(!target.exists());
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        if let Some(sentinel) = std::env::var_os(AUDIO_ERROR_SENTINEL_ENV) {
            File::create(Path::new(&sentinel)).map_err(|source| PipelineError::Io {
                path: PathBuf::from(&sentinel),
                source,
            })?;
        }
        Ok(())
    }

    fn finish_audio_error_test_child(
        status: ExitStatus,
        dir: &Path,
        log_path: &Path,
        sentinel_path: &Path,
    ) -> Result<(), PipelineError> {
        let sentinel_written = sentinel_path.exists();
        if !status.success() {
            let log = read_child_log(log_path);
            let cleanup = fs::remove_dir_all(dir);
            return Err(encode_error(
                log_path,
                format!(
                    "audio-error test child failed with {status}; sentinel={sentinel_written}, cleanup={cleanup:?}: {log}"
                ),
            ));
        }
        let cleanup = fs::remove_dir_all(dir);
        match cleanup {
            Ok(()) if sentinel_written => Ok(()),
            Ok(()) => Err(encode_error(
                log_path,
                format!(
                    "audio-error test child exited successfully but sentinel {} is missing (the test name or module path no longer matches)",
                    sentinel_path.display()
                ),
            )),
            Err(source) => Err(PipelineError::Io {
                path: dir.to_path_buf(),
                source,
            }),
        }
    }

    fn timeout_audio_error_test_child(
        child: &mut std::process::Child,
        dir: &Path,
        log_path: &Path,
    ) -> Result<(), PipelineError> {
        let kill_result = match child.kill() {
            Ok(()) => "ok".to_owned(),
            Err(err) => format!("failed: {err}"),
        };
        let wait_result = match child.wait() {
            Ok(status) => format!("exited with {status}"),
            Err(err) => format!("failed: {err}"),
        };
        let log = read_child_log(log_path);
        let cleanup = fs::remove_dir_all(dir);
        Err(encode_error(
            log_path,
            format!(
                "audio-error test child exceeded the 30s deadline; kill={kill_result}, wait={wait_result}, cleanup={cleanup:?}: {log}"
            ),
        ))
    }

    /// Parent supervision: a real child process owns the timeout, so a
    /// deadlock kills only that child instead of aborting the test harness.
    fn run_audio_error_test_parent() -> Result<(), PipelineError> {
        let dir = temp_dir("audio-error-parent")?;
        let log_path = dir.join("child.log");
        let sentinel_path = dir.join("child.sentinel");
        // Both child streams go to one file via cloned handles: no pipe buffer
        // can fill up and deadlock a verbose child before it reaches the timeout.
        let log_file = File::create(&log_path).map_err(|source| PipelineError::Io {
            path: log_path.clone(),
            source,
        })?;
        let stdout_file = log_file.try_clone().map_err(|source| PipelineError::Io {
            path: log_path.clone(),
            source,
        })?;
        let current_exe = std::env::current_exe().map_err(|source| PipelineError::Io {
            path: PathBuf::from("current test executable"),
            source,
        })?;
        let mut child = Command::new(current_exe)
            .args([
                "--exact",
                "video_transcode::tests::audio_worker_error_propagates_and_cancels_cleanly",
                "--nocapture",
            ])
            .env(AUDIO_ERROR_CHILD_ENV, "1")
            .env(AUDIO_ERROR_SENTINEL_ENV, &sentinel_path)
            .stdout(Stdio::from(stdout_file))
            .stderr(Stdio::from(log_file))
            .spawn()
            .map_err(|source| PipelineError::Io {
                path: PathBuf::from("audio-error test child"),
                source,
            })?;

        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    return finish_audio_error_test_child(status, &dir, &log_path, &sentinel_path);
                }
                Ok(None) => {}
                Err(source) => {
                    let kill_result = child.kill();
                    let wait_result = child.wait();
                    let log = read_child_log(&log_path);
                    let cleanup = fs::remove_dir_all(&dir);
                    return Err(encode_error(
                        &log_path,
                        format!(
                            "failed to poll audio-error test child: {source}; kill={kill_result:?}, wait={wait_result:?}, cleanup={cleanup:?}: {log}"
                        ),
                    ));
                }
            }
            if Instant::now() >= deadline {
                return timeout_audio_error_test_child(&mut child, &dir, &log_path);
            }
            std::thread::sleep(Duration::from_millis(25));
        }
    }

    #[test]
    fn audio_worker_error_propagates_and_cancels_cleanly() -> Result<(), PipelineError> {
        if std::env::var_os(AUDIO_ERROR_CHILD_ENV).is_some() {
            run_audio_error_test_body()
        } else {
            run_audio_error_test_parent()
        }
    }

    #[cfg(feature = "container-mpegts")]
    #[test]
    fn nvenc_source_rebase_preserves_inter_track_presentation_offset() {
        // MPEG-TS style timestamps: audio starts at 1.40 s, video presents 80 ms
        // later (PTS 1.48 s) while its decode preroll starts at DTS 1.40 s.
        // Rebasing both tracks by the same file-level origin must keep the
        // 80 ms A/V presentation offset intact.
        let mut audio = vec![ContainerPacket {
            track: 1,
            pts: 1_400_000,
            dts: 1_400_000,
            duration: 21_333,
            keyframe: true,
            data: Vec::new(),
        }];
        let mut nvenc_video = vec![ContainerPacket {
            track: 0,
            pts: 1_480_000,
            dts: 1_446_667,
            duration: 16_667,
            keyframe: true,
            data: Vec::new(),
        }];
        let origin = 1_400_000_i64;
        rebase_source_packets(&mut audio, origin);
        rebase_source_packets(&mut nvenc_video, origin);
        assert_eq!(audio[0].pts, 0);
        assert_eq!(nvenc_video[0].pts, 80_000);
        assert_eq!(nvenc_video[0].dts, 46_667);
    }

    fn write_edited_h264_aac_mp4(
        path: &Path,
        video_edit: &fc_containr::EditList,
    ) -> Result<(), PipelineError> {
        let map_err = |err: fc_containr::Error| PipelineError::RemuxFailed {
            path: path.to_path_buf(),
            reason: err.to_string(),
        };
        let encoded_video = encode_video_cpu(
            path,
            &frames(12),
            VideoEncodeMode::CpuH264 {
                rate_control: fastconv_domain::VideoRateControl::DEFAULT,
            },
            1,
        )?;
        let (audio_track, audio_packets) = encode_audio_track(
            path,
            &sine(19_200, 48_000, 2),
            48_000,
            2,
            TargetAudioCodec::Aac,
            default_config(TargetAudioCodec::Aac),
        )?;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .map_err(|err| PipelineError::Io {
                path: path.to_path_buf(),
                source: err,
            })?;
        let options = fc_containr::mp4::MuxOptions {
            brand: fc_containr::mp4::Brand::Isom,
            faststart: true,
            movie_timescale: US_TIMESCALE,
        };
        let mut muxer = fc_containr::mp4::Muxer::new(file, options).map_err(map_err)?;
        let audio_id = muxer
            .add_track(fc_containr::mp4::TrackSpec::new(
                fc_containr::TrackKind::Audio,
                US_TIMESCALE,
                fc_containr::mp4::SampleEntrySpec::Audio {
                    codec: fc_containr::mp4::AudioCodec::Aac,
                    config: crate::video_bitstream::build_aac_esds(&audio_track.config),
                    channels: 2,
                    sample_rate: 48_000,
                },
            ))
            .map_err(map_err)?;
        let video_id = muxer
            .add_track(fc_containr::mp4::TrackSpec::new(
                fc_containr::TrackKind::Video,
                US_TIMESCALE,
                fc_containr::mp4::SampleEntrySpec::Visual {
                    codec: fc_containr::mp4::VisualCodec::Avc,
                    config: encoded_video.track.config.clone(),
                    width: encoded_video.track.width.unwrap_or(64),
                    height: encoded_video.track.height.unwrap_or(64),
                },
            ))
            .map_err(map_err)?;
        for (id, list) in [
            (audio_id, &audio_packets),
            (video_id, &encoded_video.packets),
        ] {
            for packet in list {
                muxer
                    .write_packet(
                        id,
                        &fc_containr::mp4::PacketIn {
                            data: &packet.data,
                            pts: packet.pts,
                            dts: packet.dts,
                            duration: Some(packet.duration),
                            sync: packet.keyframe,
                        },
                    )
                    .map_err(map_err)?;
            }
        }
        muxer.set_edit_list(video_id, video_edit).map_err(map_err)?;
        muxer.finish().map_err(map_err)?;
        Ok(())
    }

    #[test]
    fn mp4_empty_edit_preroll_survives_transcode_rebase() -> Result<(), PipelineError> {
        let dir = temp_dir("mp4-edit-rebase")?;
        let source = dir.join("in.mp4");
        let target = dir.join("out.mp4");

        // Video carries an 80 ms empty edit plus a 120 ms media start while raw
        // video packets begin at 0 (preroll).
        let video_edit = fc_containr::EditList {
            movie_timescale: US_TIMESCALE,
            entries: vec![
                fc_containr::EditEntry {
                    segment_duration: 80_000,
                    media_time: fc_containr::EditEntry::EMPTY_MEDIA_TIME,
                    media_rate: fc_containr::EditEntry::NORMAL_RATE,
                },
                fc_containr::EditEntry {
                    segment_duration: 120_000,
                    media_time: 120_000,
                    media_rate: fc_containr::EditEntry::NORMAL_RATE,
                },
            ],
        };
        write_edited_h264_aac_mp4(&source, &video_edit)?;

        // Re-encoding audio triggers `needs_rebase = true` while video is copied
        // with its negative-PTS preroll packets and edit interval.
        transcode(
            &source,
            &target,
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Mp4,
            VideoTrackAction::Copy,
            AudioTrackAction::Encode(default_config(TargetAudioCodec::Aac)),
        )?;

        let out_file = File::open(&target).map_err(|err| PipelineError::Io {
            path: target.clone(),
            source: err,
        })?;
        let inspected = fc_containr::mp4::Demuxer::open(out_file).map_err(|err| {
            PipelineError::RemuxFailed {
                path: target.clone(),
                reason: err.to_string(),
            }
        })?;
        let out_audio = inspected
            .tracks()
            .iter()
            .find(|t| t.kind == fc_containr::TrackKind::Audio)
            .ok_or_else(|| PipelineError::RemuxFailed {
                path: target.clone(),
                reason: "missing audio track".to_owned(),
            })?;
        let out_video = inspected
            .tracks()
            .iter()
            .find(|t| t.kind == fc_containr::TrackKind::Video)
            .ok_or_else(|| PipelineError::RemuxFailed {
                path: target.clone(),
                reason: "missing video track".to_owned(),
            })?;
        assert!(
            out_audio.edit_list.entries.is_empty(),
            "audio must stay at movie time 0 after transcode rebase"
        );
        assert_eq!(out_video.edit_list.entries.len(), 2);
        assert!(out_video.edit_list.entries[0].is_empty());
        assert_eq!(out_video.edit_list.entries[0].segment_duration, 80_000);
        assert_eq!(out_video.edit_list.entries[1].media_time, 120_000);
        assert_eq!(out_video.edit_list.entries[1].segment_duration, 120_000);

        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[cfg(feature = "nvenc")]
    fn nvenc_sized_frames(width: u32, height: u32, count: usize) -> Vec<Yuv420Frame> {
        let width_usize = usize::try_from(width).unwrap_or(0);
        let height_usize = usize::try_from(height).unwrap_or(0);
        (0..count)
            .map(|index| {
                let y = (0..width_usize.saturating_mul(height_usize))
                    .map(|sample| {
                        u8::try_from(24 + (sample + index.saturating_mul(11)) % 180).unwrap_or(24)
                    })
                    .collect();
                let chroma = (width_usize / 2).saturating_mul(height_usize / 2);
                Yuv420Frame {
                    width,
                    height,
                    y,
                    u: vec![110; chroma],
                    v: vec![140; chroma],
                    pts_us: i64::try_from(index).unwrap_or(0).saturating_mul(40_000),
                    duration_us: 40_000,
                    color: YuvColor::default(),
                }
            })
            .collect()
    }

    #[cfg(feature = "nvenc")]
    fn assert_forced_nvenc_mkv_b_frames_roundtrip(
        source: &Path,
        media: &ContainerMedia,
        forced_target: &Path,
        name: &str,
        codec: VideoCodec,
        mode: VideoEncodeMode,
    ) -> Result<(), PipelineError> {
        if !crate::gpu::nvenc::codec_supports_b_frames(codec)? {
            return Ok(());
        }
        // Verify MKV mux + reopen deterministically with `disableBadapt = 1`
        // so B-frame PTS inversions are guaranteed on B-frame-capable GPUs.
        let (forced_stream, _, _) =
            crate::gpu::nvenc::encode_video_nvenc_streaming_forced_b_frames(
                source,
                &media.tracks[0],
                &media.packets,
                mode,
                0,
                || Ok(()),
            )?;
        let forced_file = File::create(forced_target).map_err(|err| PipelineError::Io {
            path: forced_target.to_path_buf(),
            source: err,
        })?;
        let forced_media = ContainerMedia {
            tracks: vec![forced_stream.track],
            packets: forced_stream.packets,
        };
        mux_video(
            &forced_file,
            forced_target,
            VideoContainerFormat::Mkv,
            &forced_media,
        )?;
        drop(forced_file);
        let forced_reopened = demux_video(forced_target, VideoContainerFormat::Mkv)?;
        assert_eq!(forced_reopened.packets.len(), 24);
        let mut forced_max_pts: Option<i64> = None;
        let mut forced_inversion = false;
        for (index, packet) in forced_reopened.packets.iter().enumerate() {
            assert!(packet.dts <= packet.pts);
            if index > 0 {
                assert!(packet.dts > forced_reopened.packets[index - 1].dts);
            }
            if let Some(prev_max) = forced_max_pts
                && packet.pts < prev_max
            {
                forced_inversion = true;
            }
            forced_max_pts = Some(forced_max_pts.map_or(packet.pts, |m| m.max(packet.pts)));
        }
        assert!(
            forced_inversion,
            "{name}: forced B-frame MKV must retain PTS inversions after reopen"
        );
        let forced_decoded = decode_video_track(
            forced_target,
            &forced_reopened.tracks[0],
            &forced_reopened.packets,
        )?;
        assert_eq!(forced_decoded.len(), 24);
        for (index, frame) in forced_decoded.iter().enumerate() {
            if index > 0 {
                assert!(
                    frame.pts_us > forced_decoded[index - 1].pts_us,
                    "{name}: forced B-frame MKV frames must decode in display order"
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "nvenc")]
    #[test]
    fn nvenc_mkv_encode_and_reopen_preserves_decode_order() -> Result<(), PipelineError> {
        if !crate::gpu::cuda_driver::test_cuda_available() {
            return Ok(());
        }
        let dir = temp_dir("nvenc-mkv-bframes")?;
        let source = dir.join("in.mp4");
        // NVENC HEVC requires at least 145x49; 256x144 with 24 frames exercises
        // real B-frames across both H.264 and HEVC.
        let video = nvenc_sized_frames(256, 144, 24);
        let encoded = encode_video_cpu(
            &source,
            &video,
            VideoEncodeMode::CpuH264 {
                rate_control: fastconv_domain::VideoRateControl::DEFAULT,
            },
            0,
        )?;
        let media = ContainerMedia {
            tracks: vec![encoded.track],
            packets: encoded.packets,
        };
        let file = File::create(&source).map_err(|err| PipelineError::Io {
            path: source.clone(),
            source: err,
        })?;
        mux_video(&file, &source, VideoContainerFormat::Mp4, &media)?;
        drop(file);

        for (name, codec, mode) in [
            (
                "out_h264.mkv",
                VideoCodec::H264,
                VideoEncodeMode::NvencH264 {
                    rate_control: fastconv_domain::VideoRateControl::DEFAULT,
                },
            ),
            (
                "out_hevc.mkv",
                VideoCodec::Hevc,
                VideoEncodeMode::NvencHevc {
                    rate_control: fastconv_domain::VideoRateControl::DEFAULT,
                },
            ),
        ] {
            let target = dir.join(name);
            transcode(
                &source,
                &target,
                VideoContainerFormat::Mp4,
                VideoContainerFormat::Mkv,
                VideoTrackAction::Encode(mode),
                AudioTrackAction::Copy,
            )?;
            let reopened = demux_video(&target, VideoContainerFormat::Mkv)?;
            assert_eq!(reopened.tracks.len(), 1);
            assert_eq!(reopened.packets.len(), 24);
            let mut max_pts_seen: Option<i64> = None;
            let mut has_pts_inversion = false;
            for (index, packet) in reopened.packets.iter().enumerate() {
                assert!(packet.dts <= packet.pts);
                if index > 0 {
                    assert!(packet.dts > reopened.packets[index - 1].dts);
                }
                if let Some(prev_max) = max_pts_seen
                    && packet.pts < prev_max
                {
                    has_pts_inversion = true;
                }
                max_pts_seen = Some(max_pts_seen.map_or(packet.pts, |m| m.max(packet.pts)));
            }
            let any_dts_lag = reopened
                .packets
                .iter()
                .any(|packet| packet.dts < packet.pts);
            assert_eq!(
                any_dts_lag, has_pts_inversion,
                "{name}: reopened MKV DTS lag must match actual PTS inversions"
            );
            let decoded = decode_video_track(&target, &reopened.tracks[0], &reopened.packets)?;
            assert_eq!(decoded.len(), 24);
            for (index, frame) in decoded.iter().enumerate() {
                if index > 0 {
                    assert!(
                        frame.pts_us > decoded[index - 1].pts_us,
                        "{name}: reopened MKV frames must decode in display order"
                    );
                }
            }
            assert_forced_nvenc_mkv_b_frames_roundtrip(
                &source,
                &media,
                &dir.join(format!("forced_{name}")),
                name,
                codec,
                mode,
            )?;
        }
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    fn make_animation_source(
        path: &Path,
        format: VideoContainerFormat,
        width: u32,
        height: u32,
        count: u32,
    ) -> Result<(), PipelineError> {
        let quality = fastconv_domain::VideoQuality::DEFAULT;
        // APNG patches its `acTL` chunk at finish, so the staged handle must be
        // readable as well as writable (matching `StagingTarget`).
        let mut options = fs::OpenOptions::new();
        let file = options
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .map_err(|source| PipelineError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        crate::video_anim::encode_animation_stream(
            format,
            quality,
            2,
            AnimationLoop::Infinite,
            &file,
            |sink| {
                for index in 0..count {
                    let color: [u8; 3] = match index % 3 {
                        0 => [220, 24, 24],
                        1 => [24, 220, 24],
                        _ => [24, 24, 220],
                    };
                    let rgb = color.repeat(
                        usize::try_from(width).unwrap_or(0) * usize::try_from(height).unwrap_or(0),
                    );
                    sink(
                        AnimFrameInfo {
                            width,
                            height,
                            pts_us: i64::from(index).saturating_mul(100_000),
                            duration_us: 100_000,
                            channels: 3,
                        },
                        &rgb,
                    )?;
                }
                Ok(())
            },
        )?;
        drop(file);
        Ok(())
    }

    // Every animation container is checked by the same metadata + decode path;
    // splitting them would duplicate the duration/geometry assertions.
    #[allow(clippy::too_many_lines)]
    fn assert_animation(
        path: &Path,
        format: VideoContainerFormat,
        width: u32,
        height: u32,
        count: usize,
        expected_duration: u64,
    ) -> Result<(), PipelineError> {
        let (media_codec, media_width, media_height, packets) = match format {
            VideoContainerFormat::Gif => {
                let media = crate::video_anim::demux_gif_metadata(path)?;
                (
                    media.tracks[0].codec,
                    media.tracks[0].width,
                    media.tracks[0].height,
                    media.packets,
                )
            }
            VideoContainerFormat::Webp => {
                let media = crate::video_anim::demux_webp_metadata(path)?;
                (
                    media.tracks[0].codec,
                    media.tracks[0].width,
                    media.tracks[0].height,
                    media.packets,
                )
            }
            VideoContainerFormat::Apng => {
                let media = crate::video_anim::demux_apng_metadata(path)?;
                (
                    media.tracks[0].codec,
                    media.tracks[0].width,
                    media.tracks[0].height,
                    media.packets,
                )
            }
            #[cfg(feature = "img-jxl")]
            VideoContainerFormat::Jxl => {
                let media = crate::video_anim::demux_jxl_metadata(path)?;
                (
                    media.tracks[0].codec,
                    media.tracks[0].width,
                    media.tracks[0].height,
                    media.packets,
                )
            }
            #[cfg(feature = "img-avif-dec")]
            VideoContainerFormat::Avif => {
                let media = crate::avif_anim::demux_avif_metadata(path)?;
                (
                    media.tracks[0].codec,
                    media.tracks[0].width,
                    media.tracks[0].height,
                    media.packets,
                )
            }
            #[cfg(feature = "img-heic-dec")]
            VideoContainerFormat::Heic => {
                let media = crate::heic_anim::demux_heic_metadata(path)?;
                (
                    media.tracks[0].codec,
                    media.tracks[0].width,
                    media.tracks[0].height,
                    media.packets,
                )
            }
            #[cfg(not(feature = "img-jxl"))]
            VideoContainerFormat::Jxl => return Ok(()),
            #[cfg(not(feature = "img-avif-dec"))]
            VideoContainerFormat::Avif => return Ok(()),
            #[cfg(not(feature = "img-heic-dec"))]
            VideoContainerFormat::Heic => return Ok(()),
            _ => return Err(decode_error(path, "expected an animation container")),
        };
        assert_eq!(media_codec, format.default_video_codec().as_video_codec());
        assert_eq!(media_width, u16::try_from(width).ok());
        assert_eq!(media_height, u16::try_from(height).ok());
        assert_eq!(packets.len(), count, "animation packet count");
        let durations: Vec<u64> = packets.iter().map(|p| p.duration).collect();
        assert!(
            durations.iter().all(|&d| d == expected_duration),
            "unexpected animation frame durations: {durations:?}"
        );

        let mut decoded = 0_usize;
        match format {
            VideoContainerFormat::Gif => {
                crate::video_anim::decode_gif_frames_streaming_rgb(path, |info, rgb| {
                    assert_eq!((info.width, info.height), (width, height));
                    assert_eq!(
                        rgb.len(),
                        usize::try_from(width).unwrap_or(0)
                            * usize::try_from(height).unwrap_or(0)
                            * 3
                    );
                    decoded = decoded.saturating_add(1);
                    Ok(())
                })?;
            }
            VideoContainerFormat::Webp => {
                crate::video_anim::decode_webp_frames_streaming_rgb(path, |info, rgb| {
                    assert_eq!((info.width, info.height), (width, height));
                    assert_eq!(
                        rgb.len(),
                        usize::try_from(width).unwrap_or(0)
                            * usize::try_from(height).unwrap_or(0)
                            * 3
                    );
                    decoded = decoded.saturating_add(1);
                    Ok(())
                })?;
            }
            VideoContainerFormat::Apng => {
                crate::video_anim::decode_apng_frames_streaming_rgb(path, |info, rgb| {
                    assert_eq!((info.width, info.height), (width, height));
                    assert_eq!(
                        rgb.len(),
                        usize::try_from(width).unwrap_or(0)
                            * usize::try_from(height).unwrap_or(0)
                            * 3
                    );
                    decoded = decoded.saturating_add(1);
                    Ok(())
                })?;
            }
            #[cfg(feature = "img-jxl")]
            VideoContainerFormat::Jxl => {
                crate::video_anim::decode_jxl_frames_streaming_rgb(path, |info, rgb| {
                    assert_eq!((info.width, info.height), (width, height));
                    assert_eq!(
                        rgb.len(),
                        usize::try_from(width).unwrap_or(0)
                            * usize::try_from(height).unwrap_or(0)
                            * 3
                    );
                    decoded = decoded.saturating_add(1);
                    Ok(())
                })?;
            }
            #[cfg(feature = "img-avif-dec")]
            VideoContainerFormat::Avif => {
                crate::avif_anim::decode_avif_frames_streaming_rgb(path, |info, _rgb| {
                    assert_eq!((info.width, info.height), (width, height));
                    decoded = decoded.saturating_add(1);
                    Ok(())
                })?;
            }
            #[cfg(feature = "img-heic-dec")]
            VideoContainerFormat::Heic => {
                crate::heic_anim::decode_heic_frames_streaming_rgb(path, |info, _rgb| {
                    assert_eq!((info.width, info.height), (width, height));
                    decoded = decoded.saturating_add(1);
                    Ok(())
                })?;
            }
            #[cfg(not(feature = "img-jxl"))]
            VideoContainerFormat::Jxl => return Ok(()),
            #[cfg(not(feature = "img-avif-dec"))]
            VideoContainerFormat::Avif => return Ok(()),
            #[cfg(not(feature = "img-heic-dec"))]
            VideoContainerFormat::Heic => return Ok(()),
            _ => return Err(decode_error(path, "expected an animation container")),
        }
        assert_eq!(decoded, count, "decoded animation frame count");
        Ok(())
    }

    fn cpu_video_mode(container: VideoContainerFormat) -> VideoEncodeMode {
        let rate_control = fastconv_domain::VideoRateControl::DEFAULT;
        if container == VideoContainerFormat::Webm {
            VideoEncodeMode::CpuVp9 { rate_control }
        } else {
            VideoEncodeMode::CpuH264 { rate_control }
        }
    }

    #[cfg(feature = "img-jxl")]
    #[cfg(all(feature = "container-avi", feature = "container-mpegts"))]
    #[test]
    fn all_video_containers_to_animation_formats_drop_audio() -> Result<(), PipelineError> {
        let dir = temp_dir("anim-targets")?;
        for container in [
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Mkv,
            VideoContainerFormat::Webm,
            VideoContainerFormat::Mov,
            VideoContainerFormat::Avi,
            VideoContainerFormat::Ts,
        ] {
            let source = dir.join(format!("src.{}", container.extension()));
            let audio = if container == VideoContainerFormat::Webm {
                TargetAudioCodec::Opus
            } else {
                TargetAudioCodec::Aac
            };
            make_source(&source, container, cpu_video_mode(container), audio)?;
            for (format, mode) in [
                (
                    VideoContainerFormat::Gif,
                    VideoEncodeMode::CpuGif {
                        quality: fastconv_domain::VideoQuality::DEFAULT,
                    },
                ),
                (
                    VideoContainerFormat::Webp,
                    VideoEncodeMode::CpuWebp {
                        quality: fastconv_domain::VideoQuality::DEFAULT,
                    },
                ),
                (
                    VideoContainerFormat::Apng,
                    VideoEncodeMode::CpuApng {
                        quality: fastconv_domain::VideoQuality::DEFAULT,
                    },
                ),
                (
                    VideoContainerFormat::Jxl,
                    VideoEncodeMode::CpuJxl {
                        quality: fastconv_domain::VideoQuality::DEFAULT,
                    },
                ),
            ] {
                let target = dir.join(format!(
                    "{}_to.{}",
                    container.extension(),
                    format.extension()
                ));
                transcode(
                    &source,
                    &target,
                    container,
                    format,
                    VideoTrackAction::Encode(mode),
                    AudioTrackAction::Drop,
                )?;
                assert_animation(&target, format, 64, 48, 4, 20_000)?;
            }
        }
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[cfg(feature = "img-jxl")]
    #[cfg(all(
        feature = "container-avi",
        feature = "container-mpegts",
        feature = "img-avif",
        feature = "img-heic"
    ))]
    #[test]
    fn animations_to_all_video_containers_on_cpu() -> Result<(), PipelineError> {
        let dir = temp_dir("anim-sources")?;
        for input in [
            VideoContainerFormat::Gif,
            VideoContainerFormat::Webp,
            VideoContainerFormat::Apng,
            VideoContainerFormat::Jxl,
            VideoContainerFormat::Avif,
            VideoContainerFormat::Heic,
        ] {
            let source = dir.join(format!("anim.{}", input.extension()));
            make_animation_source(&source, input, 64, 48, 3)?;
            for container in [
                VideoContainerFormat::Mp4,
                VideoContainerFormat::Mkv,
                VideoContainerFormat::Webm,
                VideoContainerFormat::Mov,
                VideoContainerFormat::Avi,
                VideoContainerFormat::Ts,
            ] {
                let mode = cpu_video_mode(container);
                let target = dir.join(format!(
                    "{}_to.{}",
                    input.extension(),
                    container.extension()
                ));
                transcode(
                    &source,
                    &target,
                    input,
                    container,
                    VideoTrackAction::Encode(mode),
                    AudioTrackAction::Drop,
                )?;
                let media = demux_video(&target, container)?;
                assert_eq!(media.tracks.len(), 1, "audio must not appear");
                assert_eq!(media.tracks[0].codec, mode.codec().as_video_codec());
                let frames = media.packets.iter().filter(|p| p.track == 0).count();
                assert!(
                    frames >= 3,
                    "expected decoded animation frames, got {frames}"
                );
            }
        }
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[cfg(feature = "img-jxl")]
    #[cfg(feature = "container-avi")]
    #[cfg(feature = "img-avif")]
    #[cfg(feature = "img-heic")]
    #[test]
    fn animation_bidirectional_roundtrip_including_apng_jxl() -> Result<(), PipelineError> {
        let dir = temp_dir("anim-bidirectional")?;
        for (input, output, mode) in [
            (
                VideoContainerFormat::Gif,
                VideoContainerFormat::Webp,
                VideoEncodeMode::CpuWebp {
                    quality: fastconv_domain::VideoQuality::DEFAULT,
                },
            ),
            (
                VideoContainerFormat::Webp,
                VideoContainerFormat::Gif,
                VideoEncodeMode::CpuGif {
                    quality: fastconv_domain::VideoQuality::DEFAULT,
                },
            ),
            (
                VideoContainerFormat::Apng,
                VideoContainerFormat::Jxl,
                VideoEncodeMode::CpuJxl {
                    quality: fastconv_domain::VideoQuality::DEFAULT,
                },
            ),
            (
                VideoContainerFormat::Jxl,
                VideoContainerFormat::Apng,
                VideoEncodeMode::CpuApng {
                    quality: fastconv_domain::VideoQuality::DEFAULT,
                },
            ),
            (
                VideoContainerFormat::Gif,
                VideoContainerFormat::Avif,
                VideoEncodeMode::CpuAvif {
                    quality: fastconv_domain::VideoQuality::DEFAULT,
                },
            ),
            (
                VideoContainerFormat::Avif,
                VideoContainerFormat::Webp,
                VideoEncodeMode::CpuWebp {
                    quality: fastconv_domain::VideoQuality::DEFAULT,
                },
            ),
            (
                VideoContainerFormat::Apng,
                VideoContainerFormat::Heic,
                VideoEncodeMode::CpuHeic {
                    quality: fastconv_domain::VideoQuality::DEFAULT,
                },
            ),
            (
                VideoContainerFormat::Heic,
                VideoContainerFormat::Avif,
                VideoEncodeMode::CpuAvif {
                    quality: fastconv_domain::VideoQuality::DEFAULT,
                },
            ),
            (
                VideoContainerFormat::Avif,
                VideoContainerFormat::Heic,
                VideoEncodeMode::CpuHeic {
                    quality: fastconv_domain::VideoQuality::DEFAULT,
                },
            ),
        ] {
            let source = dir.join(format!("src.{}", input.extension()));
            make_animation_source(&source, input, 32, 24, 3)?;
            let target = dir.join(format!("out.{}", output.extension()));
            transcode(
                &source,
                &target,
                input,
                output,
                VideoTrackAction::Encode(mode),
                AudioTrackAction::Drop,
            )?;
            assert_animation(&target, output, 32, 24, 3, 100_000)?;
        }
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[cfg(feature = "nvenc")]
    #[test]
    fn animation_sources_use_real_nvenc_hardware() -> Result<(), PipelineError> {
        if !crate::gpu::cuda_driver::test_cuda_available() {
            return Ok(());
        }
        let dir = temp_dir("anim-nvenc")?;
        for (input, container, mode) in [
            (
                VideoContainerFormat::Gif,
                VideoContainerFormat::Mp4,
                VideoEncodeMode::NvencH264 {
                    rate_control: fastconv_domain::VideoRateControl::DEFAULT,
                },
            ),
            (
                VideoContainerFormat::Webp,
                VideoContainerFormat::Mkv,
                VideoEncodeMode::NvencHevc {
                    rate_control: fastconv_domain::VideoRateControl::DEFAULT,
                },
            ),
        ] {
            let source = dir.join(format!("src.{}", input.extension()));
            make_animation_source(&source, input, 256, 144, 3)?;
            let target = dir.join(format!("out.{}", container.extension()));
            let report = transcode(
                &source,
                &target,
                input,
                container,
                VideoTrackAction::Encode(mode),
                AudioTrackAction::Drop,
            )?;
            assert!(
                report.hardware_device().is_some(),
                "NVENC must report the actual hardware device"
            );
            let media = demux_video(&target, container)?;
            assert_eq!(media.tracks[0].codec, mode.codec().as_video_codec());
            assert!(media.packets.len() >= 3);
        }
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[cfg(feature = "nvenc")]
    #[test]
    fn hwdecode_auto_reports_nvdec_nvenc_hardware_path() -> Result<(), PipelineError> {
        use fastconv_domain::{HardwareBackend, HardwareDecodeBackend};

        if !crate::gpu::cuda_driver::test_cuda_available() {
            return Ok(());
        }

        let dir = temp_dir("nvdec-nvenc-cli")?;
        let source = dir.join("in.mp4");
        let target = dir.join("out.mp4");
        // NVENC requires at least 320x240; the shared 64x48 test frames are
        // intentionally below the hardware minimum.
        let video_frames: Vec<Yuv420Frame> = (0..8_u32)
            .map(|index| Yuv420Frame {
                width: 320,
                height: 240,
                y: vec![u8::try_from(48 + index).unwrap_or(48); 320 * 240],
                u: vec![96; 160 * 120],
                v: vec![128; 160 * 120],
                pts_us: i64::from(index) * 40_000,
                duration_us: 40_000,
                color: YuvColor::default(),
            })
            .collect();
        let encoded = encode_video_cpu(
            &source,
            &video_frames,
            VideoEncodeMode::CpuH264 {
                rate_control: fastconv_domain::VideoRateControl::DEFAULT,
            },
            0,
        )?;
        let media = ContainerMedia {
            tracks: vec![encoded.track],
            packets: encoded.packets,
        };
        let file = File::create(&source).map_err(|source_err| PipelineError::Io {
            path: source.clone(),
            source: source_err,
        })?;
        mux_video(&file, &source, VideoContainerFormat::Mp4, &media)?;
        drop(file);
        let mode = VideoEncodeMode::NvencH264 {
            rate_control: fastconv_domain::VideoRateControl::DEFAULT,
        };
        let decode_mode = HardwareDecodeBackend::Auto
            .resolve(VideoCodec::H264, HardwareBackend::Gpu(GpuBackend::Nvenc))
            .map_err(|err| PipelineError::DecodeFailed {
                path: source.clone(),
                reason: err.to_string(),
            })?;
        assert_eq!(decode_mode, VideoDecodeMode::Nvdec);
        let plan = VideoTranscodePlan::new(
            vec![
                VideoTranscodeItem::new(
                    source.clone(),
                    target.clone(),
                    VideoContainerFormat::Mp4,
                    VideoContainerFormat::Mp4,
                    streams(&source, VideoContainerFormat::Mp4)?,
                    VideoTrackAction::Encode(mode),
                    AudioTrackAction::Drop,
                    decode_mode,
                )
                .map_err(|err| PipelineError::DecodeFailed {
                    path: source.clone(),
                    reason: err.to_string(),
                })?,
            ],
            NonZeroUsize::MIN,
        )
        .map_err(|err| PipelineError::DecodeFailed {
            path: source.clone(),
            reason: err.to_string(),
        })?;
        let report = execute_video_transcode_batch(&plan)?;
        assert_eq!(report.decode_path(), "gpu:nvdec+nvenc");
        assert!(report.hardware_device().is_some());
        let media = demux_video(&target, VideoContainerFormat::Mp4)?;
        assert_eq!(media.tracks[0].codec, VideoCodec::H264);
        assert!(
            media.packets.len() >= 8,
            "NVDEC -> NVENC output lost frames: {} packets",
            media.packets.len()
        );
        fs::remove_dir_all(&dir).map_err(|source_err| PipelineError::Io {
            path: dir.clone(),
            source: source_err,
        })?;
        Ok(())
    }

    #[test]
    fn presentation_edit_filters_clips_and_rebases_animation_frames() {
        let frame = |pts_us: i64| DecodedFrameInfo {
            width: 16,
            height: 16,
            pts_us,
            duration_us: 40_000,
            color: crate::video_codecs::YuvColor::default(),
        };
        let bounded = Some(TrackPresentation {
            start_us: 0,
            duration_us: Some(50_000),
        });
        let kept: Vec<DecodedFrameInfo> = [0, 40_000, 80_000]
            .into_iter()
            .filter_map(|pts| apply_frame_presentation_edit(bounded, frame(pts)))
            .collect();
        assert_eq!(
            kept.iter()
                .map(|f| (f.pts_us, f.duration_us))
                .collect::<Vec<_>>(),
            vec![(0, 40_000), (40_000, 10_000)],
            "last retained frame duration must be clipped to the edit end"
        );

        let shifted = Some(TrackPresentation {
            start_us: 40_000,
            duration_us: Some(80_000),
        });
        let kept: Vec<DecodedFrameInfo> = [0, 40_000, 80_000, 120_000]
            .into_iter()
            .filter_map(|pts| apply_frame_presentation_edit(shifted, frame(pts)))
            .collect();
        assert_eq!(
            kept.iter()
                .map(|f| (f.pts_us, f.duration_us))
                .collect::<Vec<_>>(),
            vec![(0, 40_000), (40_000, 40_000)],
            "frames outside the visible interval must be dropped and rebased"
        );

        let open_ended = Some(TrackPresentation {
            start_us: 40_000,
            duration_us: None,
        });
        let kept: Vec<DecodedFrameInfo> = [0, 40_000]
            .into_iter()
            .filter_map(|pts| apply_frame_presentation_edit(open_ended, frame(pts)))
            .collect();
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].pts_us, 0);
        assert_eq!(kept[0].duration_us, 40_000);
    }

    #[test]
    fn presentation_edit_keeps_pre_edit_h264_reference_packets_for_decoding()
    -> Result<(), PipelineError> {
        let path = Path::new("h264-edit-p-frame.mp4");
        let frames: Vec<Yuv420Frame> = (0..4_u8)
            .map(|idx| Yuv420Frame {
                width: 32,
                height: 32,
                y: vec![40_u8.saturating_add(idx * 40); 32 * 32],
                u: vec![128; 16 * 16],
                v: vec![128; 16 * 16],
                pts_us: i64::from(idx) * 40_000,
                duration_us: 40_000,
                color: YuvColor::default(),
            })
            .collect();
        let stream = encode_video_cpu(
            path,
            &frames,
            VideoEncodeMode::CpuH264 {
                rate_control: fastconv_domain::VideoRateControl::DEFAULT,
            },
            0,
        )?;
        assert!(stream.packets[0].keyframe, "first H.264 packet must be IDR");
        assert!(
            !stream.packets[1].keyframe,
            "second H.264 packet must be a P-frame referencing frame 0"
        );

        // Edit starts on P-frame at 40 ms and ends at 90 ms (clipping frame 2 to 10 ms).
        let edit = Some(TrackPresentation {
            start_us: 40_000,
            duration_us: Some(50_000),
        });
        let selected = select_packets_for_presentation_edit(edit, &stream.packets);
        assert_eq!(
            selected.iter().map(|p| p.pts).collect::<Vec<_>>(),
            vec![0, 40_000, 80_000],
            "pre-edit keyframe must stay in the decode span while post-edit tail is excluded"
        );

        let mut emitted = Vec::new();
        decode_video_track_streaming(path, &stream.track, selected, |info, pack| {
            let Some(edited) = apply_frame_presentation_edit(edit, info) else {
                return Ok(());
            };
            let pitch = usize::try_from(edited.width).unwrap_or(0);
            let mut nv12 = vec![0_u8; nv12_buffer_len(edited.width, edited.height, pitch)?];
            pack(&mut nv12, pitch)?;
            emitted.push((edited.pts_us, edited.duration_us, nv12[0]));
            Ok(())
        })?;

        assert_eq!(
            emitted.len(),
            2,
            "pre-edit reference frame must not be emitted"
        );
        assert_eq!(emitted[0].0, 0);
        assert_eq!(emitted[0].1, 40_000);
        assert_eq!(emitted[1].0, 40_000);
        assert_eq!(emitted[1].1, 10_000);
        assert!(
            emitted[0].2.abs_diff(80) <= 10 && emitted[1].2.abs_diff(120) <= 10,
            "decoded P-frames must carry frames 1 and 2 luma, got {emitted:?}"
        );
        Ok(())
    }

    fn vb(bps: u32) -> Result<VideoBitrate, PipelineError> {
        VideoBitrate::new(bps).map_err(|err| PipelineError::RemuxFailed {
            path: PathBuf::new(),
            reason: err.to_string(),
        })
    }

    fn audio_config(
        codec: TargetAudioCodec,
        bps: u32,
        rate: u32,
        channels: u16,
    ) -> Result<AudioEncodeConfig, PipelineError> {
        let bitrate = AudioBitrate::new(bps).map_err(|err| PipelineError::RemuxFailed {
            path: PathBuf::new(),
            reason: err.to_string(),
        })?;
        let options = AudioEncodeOptions::new(
            Some(bitrate),
            Some(
                AudioSampleRate::new(rate).map_err(|err| PipelineError::RemuxFailed {
                    path: PathBuf::new(),
                    reason: err.to_string(),
                })?,
            ),
            Some(
                AudioChannels::new(channels).map_err(|err| PipelineError::RemuxFailed {
                    path: PathBuf::new(),
                    reason: err.to_string(),
                })?,
            ),
        );
        AudioEncodeConfig::new(codec, options).map_err(|err| PipelineError::RemuxFailed {
            path: PathBuf::new(),
            reason: err.to_string(),
        })
    }

    fn video_only_source(
        path: &Path,
        codec: TargetVideoCodec,
        count: usize,
    ) -> Result<(), PipelineError> {
        let mode = match codec {
            TargetVideoCodec::H264 => VideoEncodeMode::CpuH264 {
                rate_control: VideoRateControl::DEFAULT,
            },
            TargetVideoCodec::Av1 => VideoEncodeMode::CpuAv1 {
                rate_control: VideoRateControl::DEFAULT,
            },
            TargetVideoCodec::Vp9 => VideoEncodeMode::CpuVp9 {
                rate_control: VideoRateControl::DEFAULT,
            },
            other => {
                return Err(PipelineError::RemuxFailed {
                    path: path.to_path_buf(),
                    reason: format!("{other} is not a CPU bitrate-test source"),
                });
            }
        };
        let encoded = encode_video_cpu(path, &frames(count), mode, 0)?;
        let media = ContainerMedia {
            tracks: vec![encoded.track],
            packets: encoded.packets,
        };
        let file = File::create(path).map_err(|source| PipelineError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        mux_video(&file, path, VideoContainerFormat::Mp4, &media)?;
        drop(file);
        Ok(())
    }

    fn long_audio_source(path: &Path, audio: TargetAudioCodec) -> Result<(), PipelineError> {
        let encoded = encode_video_cpu(
            path,
            &frames(4),
            VideoEncodeMode::CpuH264 {
                rate_control: VideoRateControl::DEFAULT,
            },
            0,
        )?;
        let samples = sine(48_000, 48_000, 2);
        let (audio_track, mut audio_packets) =
            encode_audio_track(path, &samples, 48_000, 2, audio, default_config(audio))?;
        for packet in &mut audio_packets {
            packet.track = 1;
        }
        let media = ContainerMedia {
            tracks: vec![encoded.track, audio_track],
            packets: encoded.packets.into_iter().chain(audio_packets).collect(),
        };
        let file = File::create(path).map_err(|source| PipelineError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        mux_video(&file, path, VideoContainerFormat::Mp4, &media)?;
        drop(file);
        Ok(())
    }

    #[test]
    fn channel_remix_handles_every_supported_ratio() -> Result<(), PipelineError> {
        let mono = [0.25_f32, 0.75];
        let stereo = [0.2_f32, 0.8, 0.4, 0.6];
        let surround = [0.1_f32, 0.2, 0.3, 0.4, 0.5, 0.6];
        assert_eq!(mix_to_channels(&stereo, 2, 2)?.as_ref(), stereo);
        let stereo_from_mono = mix_to_channels(&mono, 1, 2)?;
        assert_eq!(stereo_from_mono.as_ref(), [0.25, 0.25, 0.75, 0.75]);
        let mono_from_stereo = mix_to_channels(&stereo, 2, 1)?;
        assert_eq!(mono_from_stereo.as_ref(), [0.5, 0.5]);
        let six_from_stereo = mix_to_channels(&stereo, 2, 6)?;
        assert_eq!(six_from_stereo.len(), 12);
        assert_eq!(six_from_stereo[0], 0.2);
        assert_eq!(six_from_stereo[1], 0.8);
        assert_eq!(six_from_stereo[2], 0.5);
        let two_from_six = mix_to_channels(&surround, 6, 2)?;
        // The average of all six channels (0.35) is folded into the stereo
        // pair, so channels 2-5 reach the output and the peak stays bounded.
        assert!((two_from_six[0] - 0.225).abs() < 0.000_1);
        assert!((two_from_six[1] - 0.275).abs() < 0.000_1);
        let center_only = [0.0_f32, 0.0, 1.0, 0.0, 0.0, 0.0];
        let folded = mix_to_channels(&center_only, 6, 2)?;
        assert!(folded[0] > 0.0 && folded[1] > 0.0);
        assert_eq!(mix_to_channels(&[1.0_f32; 6], 6, 2)?.as_ref(), [1.0, 1.0]);
        let one_from_six = mix_to_channels(&surround, 6, 1)?;
        assert!((one_from_six[0] - 0.35).abs() < 0.000_1);
        assert!(mix_to_channels(&[1.0], 0, 2).is_err());
        assert!(mix_to_channels(&[1.0], 2, 0).is_err());
        Ok(())
    }

    #[test]
    fn non_stereo_reductions_preserve_every_source_channel() -> Result<(), PipelineError> {
        for to in [3_usize, 5] {
            for source_channel in 0..6 {
                let mut frame = [0.0_f32; 6];
                frame[source_channel] = 1.0;
                let mixed = mix_to_channels(&frame, 6, to)?;
                assert_eq!(mixed.len(), to);
                assert!(
                    mixed.iter().any(|sample| *sample > 0.0),
                    "6->{to} dropped source channel {source_channel}"
                );
            }
        }
        assert_eq!(
            mix_to_channels(&[1.0_f32; 6], 6, 3)?.as_ref(),
            [1.0, 1.0, 1.0]
        );
        Ok(())
    }

    #[test]
    fn mp3_effective_bitrate_band_is_checked_before_encoder_creation() -> Result<(), PipelineError>
    {
        let config =
            |bitrate: Option<u32>, rate: Option<u32>| -> Result<AudioEncodeConfig, PipelineError> {
                let to_err = |err: DomainError| PipelineError::RemuxFailed {
                    path: PathBuf::new(),
                    reason: err.to_string(),
                };
                let bitrate = bitrate
                    .map(|bps| AudioBitrate::new(bps).map_err(to_err))
                    .transpose()?;
                let rate = rate
                    .map(|hz| AudioSampleRate::new(hz).map_err(to_err))
                    .transpose()?;
                AudioEncodeConfig::new(
                    TargetAudioCodec::Mp3,
                    AudioEncodeOptions::new(bitrate, rate, None),
                )
                .map_err(to_err)
            };
        // Without an explicit bitrate, the default tracks the effective sample-rate band:
        // 128 kbps below 32 kHz (MPEG-2/2.5 ceiling is 160 kbps) and 192 kbps at/above 32 kHz.
        let default_opts = config(None, None)?;
        assert_eq!(
            checked_mp3_bitrate_kbps(default_opts, 22_050, Path::new("mp3"))?,
            MP3_LOW_RATE_BITRATE_KBPS
        );
        assert_eq!(
            checked_mp3_bitrate_kbps(default_opts, 8_000, Path::new("mp3"))?,
            MP3_LOW_RATE_BITRATE_KBPS
        );
        assert_eq!(
            checked_mp3_bitrate_kbps(default_opts, 48_000, Path::new("mp3"))?,
            MP3_BITRATE_KBPS
        );
        let rate_only = config(None, Some(22_050))?;
        assert_eq!(
            checked_mp3_bitrate_kbps(rate_only, 22_050, Path::new("mp3"))?,
            MP3_LOW_RATE_BITRATE_KBPS
        );
        // Explicit out-of-band bitrates are still rejected in both bands.
        let high_bitrate_only = config(Some(192_000), None)?;
        assert!(checked_mp3_bitrate_kbps(high_bitrate_only, 22_050, Path::new("mp3")).is_err());
        let low_bitrate_only = config(Some(16_000), None)?;
        assert!(checked_mp3_bitrate_kbps(low_bitrate_only, 48_000, Path::new("mp3")).is_err());
        // Valid explicit pairs keep working in both bands.
        let valid_low = config(Some(128_000), Some(22_050))?;
        assert_eq!(
            checked_mp3_bitrate_kbps(valid_low, 22_050, Path::new("mp3"))?,
            128
        );
        let valid_high = config(Some(64_000), Some(48_000))?;
        assert_eq!(
            checked_mp3_bitrate_kbps(valid_high, 48_000, Path::new("mp3"))?,
            64
        );
        // AAC default bitrate stays 128 kbps when frame capacity allows and
        // clamps cleanly for low-rate mono streams without touching explicit bitrates.
        let aac_default = AudioEncodeConfig::default_for(TargetAudioCodec::Aac);
        assert_eq!(configured_aac_bitrate(aac_default, 48_000, 2), 128_000);
        assert_eq!(configured_aac_bitrate(aac_default, 8_000, 1), 48_000);
        // An explicit bitrate above the frame capacity is rejected rather than
        // silently lowered by the encoder; an in-capacity pair stays legal.
        let aac_config = |bps: u32, hz: u32, ch: u16| -> Result<AudioEncodeConfig, PipelineError> {
            let to_err = |err: DomainError| PipelineError::RemuxFailed {
                path: PathBuf::new(),
                reason: err.to_string(),
            };
            let bitrate = AudioBitrate::new(bps).map_err(to_err)?;
            let rate = AudioSampleRate::new(hz).map_err(to_err)?;
            let channels = AudioChannels::new(ch).map_err(to_err)?;
            AudioEncodeConfig::new(
                TargetAudioCodec::Aac,
                AudioEncodeOptions::new(Some(bitrate), Some(rate), Some(channels)),
            )
            .map_err(to_err)
        };
        let over_capacity = aac_config(96_000, 8_000, 1)?;
        assert!(checked_aac_bitrate_bps(over_capacity, 8_000, 1, Path::new("aac")).is_err());
        let in_capacity = aac_config(32_000, 8_000, 1)?;
        assert_eq!(
            checked_aac_bitrate_bps(in_capacity, 8_000, 1, Path::new("aac"))?,
            32_000
        );
        Ok(())
    }

    #[test]
    fn cpu_vbitrate_roundtrips_and_scales_stream_size() -> Result<(), PipelineError> {
        let dir = temp_dir("cpu-vbitrate")?;
        let frame_count = 24;
        for codec in [
            TargetVideoCodec::H264,
            TargetVideoCodec::Av1,
            TargetVideoCodec::Vp9,
        ] {
            let source = dir.join(format!("{codec:?}-in.mp4").to_ascii_lowercase());
            video_only_source(&source, codec, frame_count)?;
            let mut sizes = Vec::new();
            for (label, bps) in [("low", 100_000_u32), ("high", 2_000_000)] {
                let target = dir.join(format!("{codec:?}-{label}.mp4").to_ascii_lowercase());
                let mode = match codec {
                    TargetVideoCodec::H264 => VideoEncodeMode::CpuH264 {
                        rate_control: VideoRateControl::Bitrate(vb(bps)?),
                    },
                    TargetVideoCodec::Av1 => VideoEncodeMode::CpuAv1 {
                        rate_control: VideoRateControl::Bitrate(vb(bps)?),
                    },
                    TargetVideoCodec::Vp9 => VideoEncodeMode::CpuVp9 {
                        rate_control: VideoRateControl::Bitrate(vb(bps)?),
                    },
                    other => {
                        return Err(PipelineError::RemuxFailed {
                            path: target,
                            reason: format!("unexpected {other}"),
                        });
                    }
                };
                transcode(
                    &source,
                    &target,
                    VideoContainerFormat::Mp4,
                    VideoContainerFormat::Mp4,
                    VideoTrackAction::Encode(mode),
                    AudioTrackAction::Drop,
                )?;
                let media = demux_video(&target, VideoContainerFormat::Mp4)?;
                let decoded = decode_video_track(&target, &media.tracks[0], &media.packets)?;
                assert_eq!(
                    decoded.len(),
                    frame_count,
                    "{codec:?} at {bps} bps must decode every frame"
                );
                let bytes: usize = media.packets.iter().map(|packet| packet.data.len()).sum();
                assert!(bytes > 0, "{codec:?} at {bps} bps produced no bitstream");
                sizes.push(bytes);
            }
            assert!(
                sizes[0] < sizes[1],
                "{codec:?}: low bitrate produced {} bytes, high produced {} bytes",
                sizes[0],
                sizes[1]
            );
        }
        Ok(())
    }

    #[test]
    fn audio_options_roundtrip_decodable_tracks_and_scale_bitrate() -> Result<(), PipelineError> {
        let dir = temp_dir("audio-options")?;
        for (codec, rate, channels, low, high) in [
            (
                TargetAudioCodec::Aac,
                44_100_u32,
                1_u16,
                64_000_u32,
                256_000_u32,
            ),
            (TargetAudioCodec::Opus, 48_000, 2, 64_000, 256_000),
            (TargetAudioCodec::Mp3, 44_100, 1, 64_000, 256_000),
        ] {
            let source = dir.join(format!("{codec:?}-in.mp4").to_ascii_lowercase());
            long_audio_source(&source, codec)?;
            let mut sizes = Vec::new();
            for (label, bps) in [("low", low), ("high", high)] {
                let target = dir.join(format!("{codec:?}-{label}.mp4").to_ascii_lowercase());
                let config = audio_config(codec, bps, rate, channels)?;
                transcode(
                    &source,
                    &target,
                    VideoContainerFormat::Mp4,
                    VideoContainerFormat::Mp4,
                    VideoTrackAction::Copy,
                    AudioTrackAction::Encode(config),
                )?;
                let media = demux_video(&target, VideoContainerFormat::Mp4)?;
                let index = media
                    .tracks
                    .iter()
                    .position(|track| track.codec.is_audio())
                    .ok_or_else(|| PipelineError::RemuxFailed {
                        path: target.clone(),
                        reason: "output has no audio track".to_owned(),
                    })?;
                let track = &media.tracks[index];
                assert_eq!(
                    track.sample_rate,
                    Some(rate),
                    "{codec:?} at {bps} bps sample rate"
                );
                assert_eq!(
                    track.channels,
                    Some(channels),
                    "{codec:?} at {bps} bps channels"
                );
                let packets: Vec<_> = media
                    .packets
                    .iter()
                    .filter(|packet| packet.track == index)
                    .cloned()
                    .collect();
                let (pcm, decoded_rate, decoded_channels) =
                    decode_audio_track_pcm(&target, track, &packets)?;
                assert_eq!(decoded_rate, rate, "{codec:?} decoded sample rate");
                assert_eq!(decoded_channels, channels, "{codec:?} decoded channels");
                assert!(!pcm.is_empty(), "{codec:?} decoded to no PCM");
                let bytes: usize = packets.iter().map(|packet| packet.data.len()).sum();
                assert!(bytes > 0, "{codec:?} at {bps} bps produced no packets");
                sizes.push(bytes);
            }
            assert!(
                sizes[0] < sizes[1],
                "{codec:?}: {low} bps produced {} bytes, {high} bps produced {} bytes",
                sizes[0],
                sizes[1]
            );
        }
        Ok(())
    }

    fn h264_video() -> VideoTrackAction {
        VideoTrackAction::Encode(VideoEncodeMode::CpuH264 {
            rate_control: fastconv_domain::VideoRateControl::DEFAULT,
        })
    }

    fn audio_facts(path: &Path, format: VideoContainerFormat) -> Result<(u32, u16), PipelineError> {
        let media = demux_video(path, format)?;
        let audio = media
            .tracks
            .iter()
            .find(|track| track.codec.is_audio())
            .ok_or_else(|| decode_error(path, "no audio track after transcode"))?;
        Ok((
            audio
                .sample_rate
                .ok_or_else(|| decode_error(path, "no sample rate"))?,
            audio
                .channels
                .ok_or_else(|| decode_error(path, "no channels"))?,
        ))
    }

    #[test]
    fn aac_source_transcodes_to_flac_in_mkv_mp4_and_mov() -> Result<(), PipelineError> {
        let dir = temp_dir("to-flac")?;
        let source = dir.join("aac.mp4");
        make_source(
            &source,
            VideoContainerFormat::Mp4,
            VideoEncodeMode::CpuH264 {
                rate_control: fastconv_domain::VideoRateControl::DEFAULT,
            },
            TargetAudioCodec::Aac,
        )?;
        for (name, format) in [
            ("out.mkv", VideoContainerFormat::Mkv),
            ("out.mp4", VideoContainerFormat::Mp4),
            ("out.mov", VideoContainerFormat::Mov),
        ] {
            let target = dir.join(name);
            transcode(
                &source,
                &target,
                VideoContainerFormat::Mp4,
                format,
                h264_video(),
                AudioTrackAction::Encode(default_config(TargetAudioCodec::Flac)),
            )?;
            assert_output(&target, format, VideoCodec::H264, VideoCodec::Flac)?;
            let (rate, channels) = audio_facts(&target, format)?;
            assert_eq!((rate, channels), (48_000, 2), "FLAC facts in {name}");
            let media = demux_video(&target, format)?;
            let audio = media
                .tracks
                .iter()
                .find(|track| track.codec == VideoCodec::Flac)
                .ok_or_else(|| decode_error(&target, "no FLAC track"))?;
            // Fixed-size frames need equal STREAMINFO bounds; unequal bounds
            // make readers treat frame numbers as absolute sample offsets.
            let bounds: [u8; 4] = audio
                .config
                .get(..4)
                .ok_or_else(|| decode_error(&target, "short FLAC STREAMINFO"))?
                .try_into()
                .map_err(|_| decode_error(&target, "invalid FLAC STREAMINFO bounds"))?;
            let min_block = u16::from_be_bytes([bounds[0], bounds[1]]);
            let max_block = u16::from_be_bytes([bounds[2], bounds[3]]);
            assert_eq!(
                (usize::from(min_block), usize::from(max_block)),
                (FLAC_CHUNK_FRAMES, FLAC_CHUNK_FRAMES),
                "FLAC STREAMINFO block bounds must both be {FLAC_CHUNK_FRAMES} in {name}"
            );
            let packets: Vec<_> = media
                .packets
                .iter()
                .filter(|packet| packet.track == 1)
                .cloned()
                .collect();
            let (pcm, decoded_rate, decoded_channels) =
                decode_audio_track_pcm(&target, audio, &packets)?;
            assert!(!pcm.is_empty(), "FLAC decoded to no PCM in {name}");
            assert_eq!((decoded_rate, decoded_channels), (48_000, 2));
        }
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[cfg(feature = "container-avi")]
    #[test]
    fn aac_source_transcodes_to_pcm_in_mkv_avi_and_mov() -> Result<(), PipelineError> {
        let dir = temp_dir("to-pcm")?;
        let source = dir.join("aac.mp4");
        make_source(
            &source,
            VideoContainerFormat::Mp4,
            VideoEncodeMode::CpuH264 {
                rate_control: fastconv_domain::VideoRateControl::DEFAULT,
            },
            TargetAudioCodec::Aac,
        )?;
        for (name, format) in [
            ("out.mkv", VideoContainerFormat::Mkv),
            ("out.avi", VideoContainerFormat::Avi),
            ("out.mov", VideoContainerFormat::Mov),
        ] {
            let target = dir.join(name);
            transcode(
                &source,
                &target,
                VideoContainerFormat::Mp4,
                format,
                h264_video(),
                AudioTrackAction::Encode(default_config(TargetAudioCodec::Pcm)),
            )?;
            assert_output(&target, format, VideoCodec::H264, VideoCodec::Pcm)?;
            let (rate, channels) = audio_facts(&target, format)?;
            assert_eq!((rate, channels), (48_000, 2), "PCM facts in {name}");
            let media = demux_video(&target, format)?;
            let audio = media
                .tracks
                .iter()
                .find(|track| track.codec == VideoCodec::Pcm)
                .ok_or_else(|| decode_error(&target, "no PCM track"))?;
            assert_eq!(
                audio.pcm_format,
                Some(PcmFormat::S16Le),
                "PCM format in {name}"
            );
            let packets: Vec<_> = media
                .packets
                .iter()
                .filter(|packet| packet.track == 1)
                .cloned()
                .collect();
            let (pcm, decoded_rate, decoded_channels) =
                decode_audio_track_pcm(&target, audio, &packets)?;
            assert!(!pcm.is_empty(), "PCM decoded to no samples in {name}");
            assert_eq!((decoded_rate, decoded_channels), (48_000, 2));
        }
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[test]
    fn flac_and_pcm_sources_transcode_back_to_aac_and_opus() -> Result<(), PipelineError> {
        let dir = temp_dir("from-lossless")?;
        let flac = dir.join("flac.mkv");
        let pcm = dir.join("pcm.mkv");
        for (path, codec) in [
            (&flac, TargetAudioCodec::Flac),
            (&pcm, TargetAudioCodec::Pcm),
        ] {
            make_source(
                path,
                VideoContainerFormat::Mkv,
                VideoEncodeMode::CpuH264 {
                    rate_control: fastconv_domain::VideoRateControl::DEFAULT,
                },
                codec,
            )?;
        }

        let aac_target = dir.join("back-aac.mp4");
        transcode(
            &flac,
            &aac_target,
            VideoContainerFormat::Mkv,
            VideoContainerFormat::Mp4,
            h264_video(),
            AudioTrackAction::Encode(default_config(TargetAudioCodec::Aac)),
        )?;
        assert_output(
            &aac_target,
            VideoContainerFormat::Mp4,
            VideoCodec::H264,
            VideoCodec::Aac,
        )?;

        let opus_target = dir.join("back-opus.webm");
        transcode(
            &pcm,
            &opus_target,
            VideoContainerFormat::Mkv,
            VideoContainerFormat::Webm,
            VideoTrackAction::Encode(VideoEncodeMode::CpuVp9 {
                rate_control: fastconv_domain::VideoRateControl::DEFAULT,
            }),
            AudioTrackAction::Encode(default_config(TargetAudioCodec::Opus)),
        )?;
        assert_output(
            &opus_target,
            VideoContainerFormat::Webm,
            VideoCodec::Vp9,
            VideoCodec::Opus,
        )?;
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[test]
    fn flac_and_pcm_honour_sample_rate_and_channel_options() -> Result<(), PipelineError> {
        let dir = temp_dir("lossless-options")?;
        let source = dir.join("aac.mp4");
        make_source(
            &source,
            VideoContainerFormat::Mp4,
            VideoEncodeMode::CpuH264 {
                rate_control: fastconv_domain::VideoRateControl::DEFAULT,
            },
            TargetAudioCodec::Aac,
        )?;
        let options = AudioEncodeOptions::new(
            None,
            Some(
                AudioSampleRate::new(44_100)
                    .map_err(|err| encode_error(&source, err.to_string()))?,
            ),
            Some(AudioChannels::new(1).map_err(|err| encode_error(&source, err.to_string()))?),
        );
        for (name, format, codec, expected) in [
            (
                "flac.mkv",
                VideoContainerFormat::Mkv,
                TargetAudioCodec::Flac,
                VideoCodec::Flac,
            ),
            (
                "pcm.mov",
                VideoContainerFormat::Mov,
                TargetAudioCodec::Pcm,
                VideoCodec::Pcm,
            ),
        ] {
            let target = dir.join(name);
            let config = AudioEncodeConfig::new(codec, options)
                .map_err(|err| encode_error(&target, err.to_string()))?;
            transcode(
                &source,
                &target,
                VideoContainerFormat::Mp4,
                format,
                h264_video(),
                AudioTrackAction::Encode(config),
            )?;
            assert_output(&target, format, VideoCodec::H264, expected)?;
            let (rate, channels) = audio_facts(&target, format)?;
            assert_eq!((rate, channels), (44_100, 1), "options in {name}");
        }
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[cfg(feature = "container-avi")]
    #[test]
    fn lossless_audio_remux_roundtrips() -> Result<(), PipelineError> {
        let dir = temp_dir("lossless-remux")?;
        let flac = dir.join("in.flac.mkv");
        let pcm = dir.join("in.pcm.mkv");
        for (path, codec) in [
            (&flac, TargetAudioCodec::Flac),
            (&pcm, TargetAudioCodec::Pcm),
        ] {
            make_source(
                path,
                VideoContainerFormat::Mkv,
                VideoEncodeMode::CpuH264 {
                    rate_control: fastconv_domain::VideoRateControl::DEFAULT,
                },
                codec,
            )?;
        }
        let flac_mov = dir.join("flac.mov");
        transcode(
            &flac,
            &flac_mov,
            VideoContainerFormat::Mkv,
            VideoContainerFormat::Mov,
            VideoTrackAction::Copy,
            AudioTrackAction::Copy,
        )?;
        assert_output(
            &flac_mov,
            VideoContainerFormat::Mov,
            VideoCodec::H264,
            VideoCodec::Flac,
        )?;
        let pcm_avi = dir.join("pcm.avi");
        transcode(
            &pcm,
            &pcm_avi,
            VideoContainerFormat::Mkv,
            VideoContainerFormat::Avi,
            VideoTrackAction::Copy,
            AudioTrackAction::Copy,
        )?;
        assert_output(
            &pcm_avi,
            VideoContainerFormat::Avi,
            VideoCodec::H264,
            VideoCodec::Pcm,
        )?;
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[test]
    fn flac_streaminfo_declares_equal_fixed_block_bounds() -> Result<(), PipelineError> {
        let info = flac_streaminfo(48_000, 2, 0)?;
        let bytes = flac_streaminfo_bytes(&info)?;
        let min = u16::from_be_bytes([bytes[0], bytes[1]]);
        let max = u16::from_be_bytes([bytes[2], bytes[3]]);
        assert_eq!(
            (usize::from(min), usize::from(max)),
            (FLAC_CHUNK_FRAMES, FLAC_CHUNK_FRAMES),
            "fixed-block FLAC must declare equal min/max block sizes"
        );
        Ok(())
    }

    #[test]
    fn flac_decode_accepts_full_metadata_chain_config() -> Result<(), PipelineError> {
        let dir = temp_dir("flac-full-metadata")?;
        let path = dir.join("x");
        let samples = sine(4_800, 48_000, 2);
        let (mut track, packets) = encode_audio_track(
            &path,
            &samples,
            48_000,
            2,
            TargetAudioCodec::Flac,
            default_config(TargetAudioCodec::Flac),
        )?;
        let si: [u8; 34] = track
            .config
            .as_slice()
            .try_into()
            .map_err(|_| decode_error(&path, "encode helper emitted no bare STREAMINFO"))?;
        parse_flac_streaminfo(&si).map_err(|reason| decode_error(&path, reason))?;

        // Canonical MKV/MOV configs keep every native block. Put a minimal
        // VORBIS_COMMENT after STREAMINFO: the decoder must still find the
        // validated STREAMINFO body, while remuxing must keep the whole chain.
        let mut config = Vec::new();
        config.extend_from_slice(b"fLaC");
        config.push(0x00); // STREAMINFO, more blocks follow
        config.extend_from_slice(&[0, 0, 34]);
        config.extend_from_slice(&si);
        config.push(0x84); // VORBIS_COMMENT, last block
        config.extend_from_slice(&[0, 0, 8]);
        config.extend_from_slice(&[0_u8; 8]); // empty vendor, zero comments
        track.config = config.clone();

        let (decoded, rate, channels) = decode_audio_track_pcm(&path, &track, &packets)?;
        assert_ne!(decoded, [] as [f32; 0]);
        assert_eq!((rate, channels), (48_000, 2));
        assert_eq!(
            track.config, config,
            "remux must keep the full metadata chain"
        );
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[test]
    fn lossless_whole_track_encoders_resample_rate_overrides() -> Result<(), PipelineError> {
        let dir = temp_dir("lossless-resample")?;
        let path = dir.join("x");
        let input_frames = 4_800_usize;
        let expected = expected_resampled_frames(input_frames, 48_000, 44_100);
        assert_eq!(expected, 4_410);
        let samples = sine(input_frames, 48_000, 2);
        let options = || -> Result<AudioEncodeOptions, PipelineError> {
            Ok(AudioEncodeOptions::new(
                None,
                Some(
                    AudioSampleRate::new(44_100)
                        .map_err(|err| encode_error(&path, err.to_string()))?,
                ),
                None,
            ))
        };

        let flac_config = AudioEncodeConfig::new(TargetAudioCodec::Flac, options()?)
            .map_err(|err| encode_error(&path, err.to_string()))?;
        let (flac, _) = encode_flac_track(&path, &samples, 48_000, 2, flac_config)?;
        assert_eq!(flac.sample_rate, Some(44_100));
        let packed = u64::from_be_bytes(
            flac.config
                .get(10..18)
                .ok_or_else(|| encode_error(&path, "short FLAC STREAMINFO"))?
                .try_into()
                .map_err(|_| encode_error(&path, "invalid FLAC STREAMINFO bounds"))?,
        );
        assert_eq!(
            packed & 0xF_FFFF_FFFF,
            u64::try_from(expected).unwrap_or(u64::MAX),
            "FLAC STREAMINFO must declare the resampled frame count"
        );

        let pcm_config = AudioEncodeConfig::new(TargetAudioCodec::Pcm, options()?)
            .map_err(|err| encode_error(&path, err.to_string()))?;
        let (pcm, packets) = encode_pcm_track(&path, &samples, 48_000, 2, pcm_config)?;
        assert_eq!(pcm.sample_rate, Some(44_100));
        let frames: usize = packets
            .iter()
            .map(|packet| packet.data.len())
            .sum::<usize>()
            / 4;
        assert_eq!(frames, expected, "PCM packets must hold resampled frames");
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[test]
    fn s16_quantization_roundtrips_both_signed_endpoints() {
        // -1.0 decodes from S16Le -32768 and must re-encode to -32768 exactly;
        // the positive endpoint is 32767/32768 (i16 has no +32768).
        let positive = 32_767.0_f32 / 32_768.0_f32;
        assert_eq!(to_s16_i32(-1.0_f32), -32_768);
        assert_eq!(to_s16_i32(positive), 32_767);
        assert_eq!(to_s16_i32(1.0_f32), 32_767);

        // PCM output and FLAC frames both consume these i32 samples directly,
        // so the endpoints survive either output path.
        let mut raw = Vec::with_capacity(4);
        raw.extend_from_slice(&(-32_768_i16).to_le_bytes());
        raw.extend_from_slice(&32_767_i16.to_le_bytes());
        assert_eq!(pcm_to_s16le(&[-1.0_f32, positive]), raw);
        assert_eq!(
            pcm_bytes_to_f32(&raw, PcmFormat::S16Le),
            [-1.0_f32, positive]
        );
    }

    #[test]
    fn pcm_large_packet_streams_bounded_blocks() -> Result<(), PipelineError> {
        let dir = temp_dir("pcm-large-packet")?;
        let path = dir.join("x");
        let channels = 1_u16;
        let blocks = 8_usize;
        let frames = AUDIO_PCM_CHUNK_FRAMES.saturating_mul(blocks) + 13;
        let mut data = Vec::with_capacity(frames.saturating_mul(2));
        for frame in 0..frames {
            let raw = if frame % 2 == 0 {
                -32_768_i16
            } else {
                32_767_i16
            };
            data.extend_from_slice(&raw.to_le_bytes());
        }
        let track = ContainerTrack {
            codec: VideoCodec::Pcm,
            width: None,
            height: None,
            channels: Some(channels),
            sample_rate: Some(48_000),
            config: Vec::new(),
            timescale: US_TIMESCALE,
            presentation_edit: None,
            pcm_format: Some(PcmFormat::S16Le),
        };
        let packets = vec![ContainerPacket {
            track: 0,
            pts: 0,
            dts: 0,
            duration: 0,
            keyframe: true,
            data,
        }];
        let mut block_lens = Vec::new();
        let mut decoded = Vec::new();
        decode_audio_track_chunks(
            &path,
            &track,
            &packets,
            &AtomicBool::new(false),
            |chunk, rate, decoded_channels| {
                assert_eq!(rate, 48_000);
                assert_eq!(decoded_channels, channels);
                block_lens.push(chunk.len());
                decoded.extend_from_slice(chunk);
                Ok(())
            },
        )?;
        let ready = AUDIO_PCM_CHUNK_FRAMES.saturating_mul(usize::from(channels));
        assert_eq!(block_lens.len(), blocks + 1);
        assert!(block_lens[..blocks].iter().all(|&len| len == ready));
        assert_eq!(block_lens[blocks], 13);
        assert_eq!(decoded.len(), frames);
        assert_eq!(decoded[0], -1.0_f32);
        assert_eq!(decoded[1], 32_767.0_f32 / 32_768.0_f32);
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    // ---- External audio track (--add-audio / --replace-audio) ----------------

    fn write_wav_fixture(
        path: &Path,
        rate: u32,
        channels: u16,
        frames: usize,
    ) -> Result<AudioStreamInfo, PipelineError> {
        use fc_wav::{SampleFormat, WavSpec, WavWriter};
        let spec = WavSpec {
            channels,
            sample_rate: rate,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        };
        let mut writer = WavWriter::create(path, spec).map_err(|err| PipelineError::Io {
            path: path.to_path_buf(),
            source: std::io::Error::other(err),
        })?;
        for index in 0..frames.saturating_mul(usize::from(channels)) {
            let value = i16::try_from(index % 1_001).unwrap_or(0).wrapping_sub(500);
            writer
                .write_sample(value)
                .map_err(|err| PipelineError::Io {
                    path: path.to_path_buf(),
                    source: std::io::Error::other(err),
                })?;
        }
        writer.finalize().map_err(|err| PipelineError::Io {
            path: path.to_path_buf(),
            source: std::io::Error::other(err),
        })?;
        AudioStreamInfo::new(
            NonZeroU16::new(channels)
                .ok_or_else(|| PipelineError::EmptyOutput(path.to_path_buf()))?,
            NonZeroU32::new(rate).ok_or_else(|| PipelineError::EmptyOutput(path.to_path_buf()))?,
            NonZeroU16::new(16),
            Some(u64::try_from(frames).unwrap_or(u64::MAX)),
        )
        .map_err(|err| PipelineError::RemuxFailed {
            path: path.to_path_buf(),
            reason: err.to_string(),
        })
    }

    // One argument per test input keeps the container/codec matrix explicit.
    #[allow(clippy::too_many_arguments)]
    fn run_external(
        source: &Path,
        target: &Path,
        input: VideoContainerFormat,
        output: VideoContainerFormat,
        video: VideoTrackAction,
        audio: AudioTrackAction,
        ext_path: &Path,
        ext_format: AudioInputFormat,
        ext_stream: AudioStreamInfo,
        codec: TargetAudioCodec,
        mode: ExternalAudioMode,
    ) -> Result<fastconv_domain::VideoTranscodeReport, PipelineError> {
        let track = ExternalAudioTrack::new(
            ext_path.to_path_buf(),
            ext_format,
            ext_stream,
            default_config(codec),
            mode,
            output,
        )
        .map_err(|err| PipelineError::RemuxFailed {
            path: target.to_path_buf(),
            reason: err.to_string(),
        })?;
        let streams = streams(source, input)?;
        let item = VideoTranscodeItem::with_external_audio(
            source.to_path_buf(),
            target.to_path_buf(),
            input,
            output,
            streams,
            video,
            audio,
            fastconv_domain::VideoDecodeMode::Cpu,
            Some(track),
        )
        .map_err(|err| PipelineError::RemuxFailed {
            path: target.to_path_buf(),
            reason: err.to_string(),
        })?;
        let plan = VideoTranscodePlan::new(vec![item], NonZeroUsize::MIN).map_err(|err| {
            PipelineError::RemuxFailed {
                path: target.to_path_buf(),
                reason: err.to_string(),
            }
        })?;
        execute_video_transcode_batch(&plan)
    }

    #[cfg(all(feature = "container-avi", feature = "container-mpegts"))]
    #[test]
    // The container/codec matrix is checked in one pass so each container's
    // muxed track count and added codec stay directly comparable.
    #[allow(clippy::too_many_lines)]
    fn external_audio_appends_to_every_video_container() -> Result<(), PipelineError> {
        let dir = temp_dir("external-all-containers")?;
        for (format, video_codec, audio_codec) in [
            (
                VideoContainerFormat::Mp4,
                TargetVideoCodec::H264,
                TargetAudioCodec::Aac,
            ),
            (
                VideoContainerFormat::Mov,
                TargetVideoCodec::H264,
                TargetAudioCodec::Aac,
            ),
            (
                VideoContainerFormat::Mkv,
                TargetVideoCodec::H264,
                TargetAudioCodec::Aac,
            ),
            (
                VideoContainerFormat::Webm,
                TargetVideoCodec::Vp9,
                TargetAudioCodec::Opus,
            ),
            (
                VideoContainerFormat::Avi,
                TargetVideoCodec::H264,
                TargetAudioCodec::Aac,
            ),
            (
                VideoContainerFormat::Ts,
                TargetVideoCodec::H264,
                TargetAudioCodec::Aac,
            ),
        ] {
            let extension = format.extension();
            let source = dir.join(format!("in.{extension}"));
            make_source(
                &source,
                format,
                VideoEncodeMode::CpuH264 {
                    rate_control: VideoRateControl::DEFAULT,
                },
                TargetAudioCodec::Aac,
            )
            .or_else(|_| {
                make_source(
                    &source,
                    format,
                    VideoEncodeMode::CpuVp9 {
                        rate_control: VideoRateControl::DEFAULT,
                    },
                    TargetAudioCodec::Opus,
                )
            })?;
            let wav = dir.join(format!("song-{extension}.wav"));
            let stream = write_wav_fixture(&wav, 44_100, 2, 1_920)?;
            let target = dir.join(format!("out.{extension}"));
            let added =
                format
                    .default_added_audio_codec()
                    .ok_or_else(|| PipelineError::RemuxFailed {
                        path: target.clone(),
                        reason: "container has no audio".to_owned(),
                    })?;
            run_external(
                &source,
                &target,
                format,
                format,
                VideoTrackAction::Copy,
                AudioTrackAction::Copy,
                &wav,
                AudioInputFormat::Wav,
                stream,
                added,
                ExternalAudioMode::Append,
            )?;
            let media = demux_video(&target, format)?;
            assert_eq!(
                media.tracks.len(),
                3,
                "{format} should carry copied video, copied audio and added audio"
            );
            let added_track = media
                .tracks
                .last()
                .ok_or_else(|| PipelineError::RemuxFailed {
                    path: target.clone(),
                    reason: "no added track".to_owned(),
                })?;
            assert_eq!(
                added_track.codec,
                added.as_video_codec(),
                "{format} added codec"
            );
            assert_eq!(added_track.channels, Some(2), "{format} added channels");
            assert!(
                media
                    .packets
                    .iter()
                    .any(|packet| packet.track == 2 && !packet.data.is_empty())
            );
            let _ = (video_codec, audio_codec);
        }
        Ok(())
    }

    #[test]
    fn external_audio_replace_drops_source_audio_track() -> Result<(), PipelineError> {
        let dir = temp_dir("external-replace")?;
        let source = dir.join("in.mp4");
        make_source(
            &source,
            VideoContainerFormat::Mp4,
            VideoEncodeMode::CpuH264 {
                rate_control: VideoRateControl::DEFAULT,
            },
            TargetAudioCodec::Aac,
        )?;
        let wav = dir.join("song.wav");
        let stream = write_wav_fixture(&wav, 22_050, 1, 2_048)?;
        let target = dir.join("out.mp4");
        run_external(
            &source,
            &target,
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Mp4,
            VideoTrackAction::Copy,
            AudioTrackAction::Drop,
            &wav,
            AudioInputFormat::Wav,
            stream,
            TargetAudioCodec::Aac,
            ExternalAudioMode::Replace,
        )?;
        let media = demux_video(&target, VideoContainerFormat::Mp4)?;
        assert_eq!(
            media.tracks.len(),
            2,
            "replace keeps video and added audio only"
        );
        assert!(
            media
                .tracks
                .iter()
                .all(|track| track.codec.is_video() || track.codec == VideoCodec::Aac)
        );
        Ok(())
    }

    #[cfg(feature = "container-avi")]
    #[test]
    fn external_audio_rebases_copied_video_with_nonzero_timestamps() -> Result<(), PipelineError> {
        let dir = temp_dir("external-rebase")?;
        let source = dir.join("in.mp4");
        make_source(
            &source,
            VideoContainerFormat::Mp4,
            VideoEncodeMode::CpuH264 {
                rate_control: VideoRateControl::DEFAULT,
            },
            TargetAudioCodec::Aac,
        )?;
        // Shift only the video track. A uniform shift is normalized to zero by
        // the MP4 muxer, but leaving source audio at zero makes the video's
        // +500 ms origin observable after reopening the fixture. Replacing the
        // audio drops that zero-origin track, so the surviving video is the
        // sole source of the rebase origin.
        let media = demux_video(&source, VideoContainerFormat::Mp4)?;
        let shifted = ContainerMedia {
            tracks: media.tracks,
            packets: media
                .packets
                .into_iter()
                .map(|mut packet| {
                    if packet.track == 0 {
                        packet.pts = packet.pts.saturating_add(500_000);
                        packet.dts = packet.dts.saturating_add(500_000);
                    }
                    packet
                })
                .collect(),
        };
        let file = File::create(&source).map_err(|source_err| PipelineError::Io {
            path: source.clone(),
            source: source_err,
        })?;
        mux_video(&file, &source, VideoContainerFormat::Mp4, &shifted)?;
        drop(file);

        let min_pts = |media: &ContainerMedia, track: usize| {
            media
                .packets
                .iter()
                .filter(|packet| packet.track == track)
                .map(|packet| packet.pts)
                .min()
                .unwrap_or(1)
        };
        let before = demux_video(&source, VideoContainerFormat::Mp4)?;
        assert_eq!(
            min_pts(&before, 0),
            500_000,
            "fixture must preserve the video's nonzero origin after reopening"
        );
        assert_eq!(
            min_pts(&before, 1),
            0,
            "source audio stays at zero as the track dropped by --replace-audio"
        );

        let wav = dir.join("song.wav");
        let stream = write_wav_fixture(&wav, 48_000, 2, 1_920)?;
        let target = dir.join("out.mp4");
        run_external(
            &source,
            &target,
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Mp4,
            VideoTrackAction::Copy,
            AudioTrackAction::Drop,
            &wav,
            AudioInputFormat::Wav,
            stream,
            TargetAudioCodec::Aac,
            ExternalAudioMode::Replace,
        )?;
        let media = demux_video(&target, VideoContainerFormat::Mp4)?;
        // Check each track separately: a global minimum would pass even if the
        // copied video kept its original 500,000 µs offset while the added
        // track (which always starts at zero) masked it.
        assert_eq!(min_pts(&media, 0), 0, "copied video must rebase to zero");
        assert_eq!(min_pts(&media, 1), 0, "added audio must start at zero");
        Ok(())
    }

    #[test]
    fn external_audio_from_video_track_and_codec_options() -> Result<(), PipelineError> {
        let dir = temp_dir("external-video-source")?;
        let video_source = dir.join("in.mp4");
        make_source(
            &video_source,
            VideoContainerFormat::Mp4,
            VideoEncodeMode::CpuH264 {
                rate_control: VideoRateControl::DEFAULT,
            },
            TargetAudioCodec::Aac,
        )?;
        let (track, packets) = crate::video_container::demux_video_audio_track(
            &video_source,
            VideoContainerFormat::Mp4,
            0,
        )?;
        let stream = AudioStreamInfo::new(
            NonZeroU16::new(track.channels.unwrap_or(2)).ok_or_else(|| {
                PipelineError::DecodeFailed {
                    path: video_source.clone(),
                    reason: "zero channels".to_owned(),
                }
            })?,
            NonZeroU32::new(track.sample_rate.unwrap_or(48_000)).ok_or_else(|| {
                PipelineError::DecodeFailed {
                    path: video_source.clone(),
                    reason: "zero rate".to_owned(),
                }
            })?,
            None,
            Some(u64::try_from(packets.len()).unwrap_or(u64::MAX)),
        )
        .map_err(|err| PipelineError::RemuxFailed {
            path: video_source.clone(),
            reason: err.to_string(),
        })?;
        let target = dir.join("out.mkv");
        run_external(
            &video_source,
            &target,
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Mkv,
            VideoTrackAction::Copy,
            AudioTrackAction::Copy,
            &video_source,
            AudioInputFormat::Video {
                container: VideoAudioContainer::Mp4,
                track_index: 0,
            },
            stream,
            TargetAudioCodec::Opus,
            ExternalAudioMode::Append,
        )?;
        let media = demux_video(&target, VideoContainerFormat::Mkv)?;
        assert_eq!(media.tracks.len(), 3);
        assert_eq!(
            media.tracks.last().map(|track| track.codec),
            Some(VideoCodec::Opus)
        );
        Ok(())
    }

    #[test]
    fn decode_external_f32_rejects_empty_and_reports_rate_channels() -> Result<(), PipelineError> {
        let dir = temp_dir("external-decode")?;
        let wav = dir.join("empty.wav");
        let stream = write_wav_fixture(&wav, 48_000, 2, 0)?;
        assert!(matches!(
            crate::audio::decode_audio_source_f32(&wav, AudioInputFormat::Wav, &stream),
            Err(PipelineError::EmptyOutput(_))
        ));
        let tone = dir.join("tone.wav");
        let stream = write_wav_fixture(&tone, 22_050, 1, 4_096)?;
        let (pcm, rate, channels) =
            crate::audio::decode_audio_source_f32(&tone, AudioInputFormat::Wav, &stream)?;
        assert_eq!(rate, 22_050);
        assert_eq!(channels, 1);
        assert_eq!(pcm.len(), 4_096);
        Ok(())
    }

    // Every container/codec pair that can carry an added audio track is muxed
    // and reopened here, including its codec-private configuration blob.
    #[allow(clippy::too_many_lines)]
    #[cfg(all(feature = "container-avi", feature = "container-mpegts"))]
    #[test]
    fn external_audio_private_data_survives_every_container_codec_pair() -> Result<(), PipelineError>
    {
        let dir = temp_dir("external-codec-matrix")?;
        for (container, codec) in [
            (VideoContainerFormat::Mp4, TargetAudioCodec::Aac),
            (VideoContainerFormat::Mp4, TargetAudioCodec::Opus),
            (VideoContainerFormat::Mp4, TargetAudioCodec::Mp3),
            (VideoContainerFormat::Mp4, TargetAudioCodec::Flac),
            (VideoContainerFormat::Mov, TargetAudioCodec::Pcm),
            (VideoContainerFormat::Mov, TargetAudioCodec::Flac),
            (VideoContainerFormat::Mkv, TargetAudioCodec::Vorbis),
            (VideoContainerFormat::Mkv, TargetAudioCodec::Flac),
            (VideoContainerFormat::Mkv, TargetAudioCodec::Pcm),
            (VideoContainerFormat::Webm, TargetAudioCodec::Vorbis),
            (VideoContainerFormat::Avi, TargetAudioCodec::Mp3),
            (VideoContainerFormat::Avi, TargetAudioCodec::Pcm),
            (VideoContainerFormat::Ts, TargetAudioCodec::Opus),
            (VideoContainerFormat::Ts, TargetAudioCodec::Mp3),
        ] {
            let extension = container.extension();
            let source = dir.join(format!(
                "src-{extension}-{}.{}",
                codec.cli_name(),
                extension
            ));
            let webm = container == VideoContainerFormat::Webm;
            make_source(
                &source,
                container,
                if webm {
                    VideoEncodeMode::CpuVp9 {
                        rate_control: VideoRateControl::DEFAULT,
                    }
                } else {
                    VideoEncodeMode::CpuH264 {
                        rate_control: VideoRateControl::DEFAULT,
                    }
                },
                if webm {
                    TargetAudioCodec::Opus
                } else {
                    TargetAudioCodec::Aac
                },
            )?;
            let wav = dir.join(format!("song-{extension}-{}.wav", codec.cli_name()));
            let stream = write_wav_fixture(&wav, 44_100, 2, 1_920)?;
            let target = dir.join(format!(
                "out-{extension}-{}.{}",
                codec.cli_name(),
                extension
            ));
            run_external(
                &source,
                &target,
                container,
                container,
                VideoTrackAction::Copy,
                AudioTrackAction::Copy,
                &wav,
                AudioInputFormat::Wav,
                stream,
                codec,
                ExternalAudioMode::Append,
            )?;
            let media = demux_video(&target, container)?;
            let added = media
                .tracks
                .last()
                .ok_or_else(|| PipelineError::RemuxFailed {
                    path: target.clone(),
                    reason: "added track is missing".to_owned(),
                })?;
            assert_eq!(added.codec, codec.as_video_codec(), "{container}/{codec}");
            match codec {
                TargetAudioCodec::Aac => assert!(!added.config.is_empty(), "{container}: esds"),
                TargetAudioCodec::Opus => assert!(
                    added.config.starts_with(b"OpusHead"),
                    "{container}: OpusHead"
                ),
                TargetAudioCodec::Vorbis => {
                    assert!(!added.config.is_empty(), "{container}: Xiph headers");
                }
                TargetAudioCodec::Flac => {
                    assert!(added.config.len() >= 34, "{container}: STREAMINFO");
                }
                TargetAudioCodec::Mp3 => {}
                TargetAudioCodec::Pcm => assert!(added.pcm_format.is_some(), "{container}: lpcm"),
            }
        }
        Ok(())
    }

    #[cfg(feature = "container-avi")]
    #[test]
    fn external_audio_opus_tail_uses_constant_duration_for_avi() -> Result<(), PipelineError> {
        let dir = temp_dir("external-avi-opus-tail")?;
        let source = dir.join("in.avi");
        make_source(
            &source,
            VideoContainerFormat::Avi,
            VideoEncodeMode::CpuH264 {
                rate_control: VideoRateControl::DEFAULT,
            },
            TargetAudioCodec::Aac,
        )?;
        // 2,048 samples plus the encoder pre-skip is not a multiple of the
        // 960-sample Opus frame, so the encoder's final packet has a short
        // exact duration. AVI has only one dwScale per stream and rejects it.
        let wav = dir.join("song.wav");
        let stream = write_wav_fixture(&wav, 48_000, 2, 2_048)?;
        let target = dir.join("out.avi");
        run_external(
            &source,
            &target,
            VideoContainerFormat::Avi,
            VideoContainerFormat::Avi,
            VideoTrackAction::Copy,
            AudioTrackAction::Copy,
            &wav,
            AudioInputFormat::Wav,
            stream,
            TargetAudioCodec::Opus,
            ExternalAudioMode::Append,
        )?;
        let media = demux_video(&target, VideoContainerFormat::Avi)?;
        let opus_index = media
            .tracks
            .iter()
            .position(|track| track.codec == VideoCodec::Opus)
            .ok_or_else(|| PipelineError::RemuxFailed {
                path: target.clone(),
                reason: "added Opus track is missing".to_owned(),
            })?;
        let added: Vec<u64> = media
            .packets
            .iter()
            .filter(|packet| packet.track == opus_index)
            .map(|packet| packet.duration)
            .collect();
        assert!(!added.is_empty(), "AVI must contain the added Opus packets");
        assert!(
            added.iter().all(|duration| *duration == 20_000),
            "AVI Opus packets must declare one constant nominal duration: {added:?}"
        );
        Ok(())
    }

    #[test]
    fn external_audio_aligns_with_copied_tracks_when_dts_precedes_pts() -> Result<(), PipelineError>
    {
        let dir = temp_dir("external-dts-before-pts")?;
        let source = dir.join("in.mp4");
        make_source(
            &source,
            VideoContainerFormat::Mp4,
            VideoEncodeMode::CpuH264 {
                rate_control: VideoRateControl::DEFAULT,
            },
            TargetAudioCodec::Aac,
        )?;
        // Give the copied video a decode origin ahead of its first presentation.
        let media = demux_video(&source, VideoContainerFormat::Mp4)?;
        let shifted = ContainerMedia {
            tracks: media.tracks,
            packets: media
                .packets
                .into_iter()
                .map(|mut packet| {
                    if packet.track == 0 {
                        packet.dts = packet.dts.saturating_sub(80_000);
                    }
                    packet
                })
                .collect(),
        };
        let file = File::create(&source).map_err(|source_err| PipelineError::Io {
            path: source.clone(),
            source: source_err,
        })?;
        mux_video(&file, &source, VideoContainerFormat::Mp4, &shifted)?;
        drop(file);

        let demuxed = demux_video(&source, VideoContainerFormat::Mp4)?;
        let decode_origin = demuxed.packets.iter().map(|p| p.dts).min().unwrap_or(0);
        let presentation_origin = demuxed.packets.iter().map(|p| p.pts).min().unwrap_or(0);
        assert!(
            decode_origin < presentation_origin,
            "fixture must start DTS before PTS"
        );

        // First presentation time of every track, with and without the added track.
        let first_pts = |path: &Path| -> Result<Vec<i64>, PipelineError> {
            let media = demux_video(path, VideoContainerFormat::Mp4)?;
            Ok((0..media.tracks.len())
                .map(|track| {
                    media
                        .packets
                        .iter()
                        .filter(|packet| packet.track == track)
                        .map(|packet| packet.pts)
                        .min()
                        .unwrap_or(i64::MAX)
                })
                .collect())
        };

        let copy_only = dir.join("copy-only.mp4");
        transcode(
            &source,
            &copy_only,
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Mp4,
            VideoTrackAction::Copy,
            AudioTrackAction::Copy,
        )?;
        let baseline = first_pts(&copy_only)?;

        let wav = dir.join("song.wav");
        let stream = write_wav_fixture(&wav, 48_000, 2, 1_920)?;
        let added = dir.join("added.mp4");
        run_external(
            &source,
            &added,
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Mp4,
            VideoTrackAction::Copy,
            AudioTrackAction::Copy,
            &wav,
            AudioInputFormat::Wav,
            stream,
            TargetAudioCodec::Aac,
            ExternalAudioMode::Append,
        )?;
        let with_added = first_pts(&added)?;
        assert_eq!(with_added.len(), 3);
        assert_eq!(with_added[0], baseline[0], "copied video start");
        assert_eq!(with_added[1], baseline[1], "copied audio start");
        assert_eq!(
            with_added[2], baseline[0],
            "added audio must start at the source presentation start"
        );
        Ok(())
    }

    // The copy-only and added-track timelines are compared in one pass so
    // every visible start stays directly comparable.
    #[allow(clippy::too_many_lines)]
    #[cfg(feature = "container-avi")]
    #[test]
    fn external_audio_keeps_copy_only_visible_starts_with_edit_preroll() -> Result<(), PipelineError>
    {
        let dir = temp_dir("external-edit-preroll")?;
        let source = dir.join("in.mp4");
        // 10 x 20 ms frames = 200 ms: after a -40 ms shift, packets span
        // [-40 ms, 160 ms), leaving both preroll packets below 80 ms and
        // visible video frames inside [80 ms, 160 ms).
        make_source_with_frames(
            &source,
            VideoContainerFormat::Mp4,
            VideoEncodeMode::CpuH264 {
                rate_control: VideoRateControl::DEFAULT,
            },
            TargetAudioCodec::Aac,
            10,
        )?;
        // Video becomes visible only at 80 ms while retaining preroll packets
        // below that edit; copied audio stays visible from zero.
        let media = demux_video(&source, VideoContainerFormat::Mp4)?;
        let mut tracks = media.tracks;
        tracks[0].presentation_edit = Some(TrackPresentation {
            start_us: 80_000,
            duration_us: None,
        });
        let packets = media
            .packets
            .into_iter()
            .map(|mut packet| {
                if packet.track == 0 {
                    packet.pts = packet.pts.saturating_sub(40_000);
                    packet.dts = packet.dts.saturating_sub(40_000);
                }
                packet
            })
            .collect();
        let file = File::create(&source).map_err(|source_err| PipelineError::Io {
            path: source.clone(),
            source: source_err,
        })?;
        mux_video(
            &file,
            &source,
            VideoContainerFormat::Mp4,
            &ContainerMedia { tracks, packets },
        )?;
        drop(file);

        let demuxed = demux_video(&source, VideoContainerFormat::Mp4)?;
        assert_eq!(
            demuxed.tracks[0]
                .presentation_edit
                .map(|edit| edit.start_us),
            Some(80_000)
        );
        assert!(
            demuxed
                .packets
                .iter()
                .filter(|packet| packet.track == 0)
                .any(|packet| packet.pts < 0),
            "fixture must retain preroll below the visible start"
        );
        assert!(
            demuxed
                .packets
                .iter()
                .filter(|packet| packet.track == 0)
                .any(|packet| packet.pts >= 80_000),
            "fixture must contain visible video frames inside the edit interval"
        );

        let visible_starts = |path: &Path| -> Result<Vec<i64>, PipelineError> {
            let media = demux_video(path, VideoContainerFormat::Mp4)?;
            Ok(visible_track_starts(&media)
                .into_iter()
                .map(|start| start.unwrap_or(i64::MAX))
                .collect())
        };

        let copy_only = dir.join("copy-only.mp4");
        transcode(
            &source,
            &copy_only,
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Mp4,
            VideoTrackAction::Copy,
            AudioTrackAction::Copy,
        )?;
        let baseline = visible_starts(&copy_only)?;

        let wav = dir.join("song.wav");
        let stream = write_wav_fixture(&wav, 48_000, 2, 1_920)?;
        let added = dir.join("added.mp4");
        run_external(
            &source,
            &added,
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Mp4,
            VideoTrackAction::Copy,
            AudioTrackAction::Copy,
            &wav,
            AudioInputFormat::Wav,
            stream,
            TargetAudioCodec::Aac,
            ExternalAudioMode::Append,
        )?;
        let reopened = demux_video(&added, VideoContainerFormat::Mp4)?;
        let with_added: Vec<i64> = visible_track_starts(&reopened)
            .into_iter()
            .map(|start| start.unwrap_or(i64::MAX))
            .collect();
        assert_eq!(with_added.len(), 3);
        assert_eq!(with_added[0], baseline[0], "video visible start");
        assert_eq!(with_added[1], baseline[1], "copied audio visible start");
        assert_eq!(
            with_added[2], baseline[1],
            "added audio aligns with the earliest copied visible start"
        );
        assert!(
            reopened
                .packets
                .iter()
                .filter(|packet| packet.track == 0)
                .any(|packet| packet.pts < with_added[0]),
            "reopened video must retain preroll frames below the visible start"
        );
        assert!(
            reopened
                .packets
                .iter()
                .filter(|packet| packet.track == 0)
                .any(|packet| packet.pts >= with_added[0]),
            "reopened video must contain visible frames inside the edit interval"
        );
        Ok(())
    }

    // Compares `--replace-audio` and `--add-audio` on the same delayed-video
    // source in one pass so both timeline invariants stay side by side.
    #[allow(clippy::too_many_lines)]
    #[test]
    fn external_audio_replace_excludes_dropped_source_audio_from_origin()
    -> Result<(), PipelineError> {
        let dir = temp_dir("external-replace-origin")?;
        let source = dir.join("in.mp4");
        make_source_with_frames(
            &source,
            VideoContainerFormat::Mp4,
            VideoEncodeMode::CpuH264 {
                rate_control: VideoRateControl::DEFAULT,
            },
            TargetAudioCodec::Aac,
            10,
        )?;
        // Original audio starts at 0 ms while video becomes visible at 80 ms
        // (retaining preroll frames below 80 ms and visible frames at >= 80 ms).
        let media = demux_video(&source, VideoContainerFormat::Mp4)?;
        let mut tracks = media.tracks;
        tracks[0].presentation_edit = Some(TrackPresentation {
            start_us: 80_000,
            duration_us: None,
        });
        let packets = media
            .packets
            .into_iter()
            .map(|mut packet| {
                if packet.track == 0 {
                    packet.pts = packet.pts.saturating_sub(40_000);
                    packet.dts = packet.dts.saturating_sub(40_000);
                }
                packet
            })
            .collect();
        let file = File::create(&source).map_err(|source_err| PipelineError::Io {
            path: source.clone(),
            source: source_err,
        })?;
        mux_video(
            &file,
            &source,
            VideoContainerFormat::Mp4,
            &ContainerMedia { tracks, packets },
        )?;
        drop(file);

        let wav = dir.join("song.wav");
        let stream = write_wav_fixture(&wav, 48_000, 2, 1_920)?;

        // Replace mode drops the 0 ms source audio, so the shared origin must
        // come from the surviving video track (80 ms) and both output tracks
        // must become visible together at movie time 0.
        let replaced = dir.join("replaced.mp4");
        run_external(
            &source,
            &replaced,
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Mp4,
            VideoTrackAction::Copy,
            AudioTrackAction::Drop,
            &wav,
            AudioInputFormat::Wav,
            stream,
            TargetAudioCodec::Aac,
            ExternalAudioMode::Replace,
        )?;
        let replaced_media = demux_video(&replaced, VideoContainerFormat::Mp4)?;
        let replaced_starts: Vec<i64> = visible_track_starts(&replaced_media)
            .into_iter()
            .map(|start| start.unwrap_or(i64::MAX))
            .collect();
        assert_eq!(replaced_starts, vec![0, 0]);
        assert!(
            replaced_media
                .packets
                .iter()
                .filter(|packet| packet.track == 0)
                .any(|packet| packet.pts < 0),
            "replaced video must retain preroll frames below movie time 0"
        );
        assert!(
            replaced_media
                .packets
                .iter()
                .filter(|packet| packet.track == 0)
                .any(|packet| packet.pts >= 0),
            "replaced video must contain visible frames at or after movie time 0"
        );

        // Append mode retains the 0 ms source audio, so its 80 ms lead over
        // video stays intact and the added track aligns with it at 0 ms.
        let appended = dir.join("appended.mp4");
        run_external(
            &source,
            &appended,
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Mp4,
            VideoTrackAction::Copy,
            AudioTrackAction::Copy,
            &wav,
            AudioInputFormat::Wav,
            stream,
            TargetAudioCodec::Aac,
            ExternalAudioMode::Append,
        )?;
        let appended_media = demux_video(&appended, VideoContainerFormat::Mp4)?;
        let appended_starts: Vec<i64> = visible_track_starts(&appended_media)
            .into_iter()
            .map(|start| start.unwrap_or(i64::MAX))
            .collect();
        assert_eq!(appended_starts, vec![80_000, 0, 0]);
        Ok(())
    }

    #[test]
    fn external_audio_aligns_when_edit_start_precedes_pts_base() -> Result<(), PipelineError> {
        let dir = temp_dir("external-edit-below-pts-base")?;
        let source = dir.join("in.mp4");
        make_source(
            &source,
            VideoContainerFormat::Mp4,
            VideoEncodeMode::CpuH264 {
                rate_control: VideoRateControl::DEFAULT,
            },
            TargetAudioCodec::Aac,
        )?;
        let base_media = demux_video(&source, VideoContainerFormat::Mp4)?;
        let mut video_track = base_media.tracks[0].clone();
        video_track.presentation_edit = Some(TrackPresentation {
            start_us: 0,
            duration_us: None,
        });
        let video_packets: Vec<ContainerPacket> = base_media
            .packets
            .into_iter()
            .filter(|packet| packet.track == 0)
            .map(|mut packet| {
                packet.pts = packet.pts.saturating_add(80_000);
                packet.dts = packet.dts.saturating_add(80_000);
                packet
            })
            .collect();
        let edited_media = ContainerMedia {
            tracks: vec![video_track],
            packets: video_packets,
        };
        assert_eq!(visible_track_starts(&edited_media), vec![Some(80_000)]);

        let wav = dir.join("song.wav");
        let stream = write_wav_fixture(&wav, 48_000, 2, 1_920)?;
        let to_err = |err: DomainError| PipelineError::RemuxFailed {
            path: source.clone(),
            reason: err.to_string(),
        };
        let external = ExternalAudioTrack::new(
            wav,
            AudioInputFormat::Wav,
            stream,
            default_config(TargetAudioCodec::Aac),
            ExternalAudioMode::Append,
            VideoContainerFormat::Mp4,
        )
        .map_err(to_err)?;
        let item = VideoTranscodeItem::with_external_audio(
            source.clone(),
            dir.join("out.mp4"),
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Mp4,
            streams(&source, VideoContainerFormat::Mp4)?,
            VideoTrackAction::Copy,
            AudioTrackAction::Copy,
            fastconv_domain::VideoDecodeMode::Cpu,
            Some(external),
        )
        .map_err(to_err)?;

        let origin = file_timeline_origin(&edited_media, &item, true);
        assert_eq!(origin, 80_000);

        // Rebasing by `origin` aligns the video with added audio at movie
        // time 0 in both MP4 and MKV without a spurious 80 ms delay.
        let mut rebased_track = edited_media.tracks[0].clone();
        rebased_track.presentation_edit = rebased_track
            .presentation_edit
            .map(|edit| edit.shifted(origin.saturating_neg()));
        let mut combined_packets = edited_media.packets;
        rebase_source_packets(&mut combined_packets, origin);
        let (audio_track, mut audio_packets) = encode_audio_track(
            &source,
            &sine(1_920, 48_000, 2),
            48_000,
            2,
            TargetAudioCodec::Aac,
            default_config(TargetAudioCodec::Aac),
        )?;
        for packet in &mut audio_packets {
            packet.track = 1;
        }
        combined_packets.extend(audio_packets);
        combined_packets.sort_by_key(|packet| (packet.dts, packet.track));
        let combined = ContainerMedia {
            tracks: vec![rebased_track, audio_track],
            packets: combined_packets,
        };

        for format in [VideoContainerFormat::Mp4, VideoContainerFormat::Mkv] {
            let out = dir.join(format!("aligned.{}", format.extension()));
            let out_file = File::create(&out).map_err(|source_err| PipelineError::Io {
                path: out.clone(),
                source: source_err,
            })?;
            mux_video(&out_file, &out, format, &combined)?;
            drop(out_file);
            let reopened = demux_video(&out, format)?;
            let starts: Vec<i64> = visible_track_starts(&reopened)
                .into_iter()
                .map(|start| start.unwrap_or(i64::MAX))
                .collect();
            assert_eq!(starts, vec![0, 0], "{format:?}: aligned at 0");
        }
        Ok(())
    }

    #[test]
    fn external_audio_low_rate_wav_encodes_with_default_mp3_and_aac_bitrates()
    -> Result<(), PipelineError> {
        let dir = temp_dir("external-low-rate-defaults")?;
        let source = dir.join("in.mp4");
        make_source(
            &source,
            VideoContainerFormat::Mp4,
            VideoEncodeMode::CpuH264 {
                rate_control: VideoRateControl::DEFAULT,
            },
            TargetAudioCodec::Aac,
        )?;

        for (label, sample_rate, codec) in [
            ("mp3-22k", 22_050_u32, TargetAudioCodec::Mp3),
            ("aac-8k", 8_000_u32, TargetAudioCodec::Aac),
        ] {
            let wav = dir.join(format!("{label}.wav"));
            let stream = write_wav_fixture(&wav, sample_rate, 1, 2_048)?;
            let target = dir.join(format!("{label}.mp4"));
            run_external(
                &source,
                &target,
                VideoContainerFormat::Mp4,
                VideoContainerFormat::Mp4,
                VideoTrackAction::Copy,
                AudioTrackAction::Drop,
                &wav,
                AudioInputFormat::Wav,
                stream,
                codec,
                ExternalAudioMode::Replace,
            )?;
            let reopened = demux_video(&target, VideoContainerFormat::Mp4)?;
            assert_eq!(
                reopened.tracks.len(),
                2,
                "{label}: video + replacement audio"
            );
            let added = &reopened.tracks[1];
            assert_eq!(added.codec, codec.as_video_codec(), "{label}: codec");
            assert_eq!(added.sample_rate, Some(sample_rate), "{label}: sample rate");
            assert_eq!(added.channels, Some(1), "{label}: mono channels");
            assert!(
                reopened.packets.iter().any(|packet| packet.track == 1),
                "{label}: encoded audio packets must be present"
            );
        }
        Ok(())
    }

    #[test]
    fn downscale_preflight_budgets_source_planes() -> Result<(), PipelineError> {
        use crate::filter_hook::tests::TargetFilter;

        // 400 1080p frames retain 1,244,160,000 bytes of source planes, while
        // the 640x360 target needs only 138,240,000. The source estimate must
        // still be rejected before decode_video_track allocates those planes.
        let track = ContainerTrack {
            codec: VideoCodec::H264,
            width: Some(1_920),
            height: Some(1_080),
            channels: None,
            sample_rate: None,
            config: Vec::new(),
            timescale: US_TIMESCALE,
            presentation_edit: None,
            pcm_format: None,
        };
        let estimates = estimated_decoded_bytes(
            &track,
            400,
            &TargetFilter {
                width: 640,
                height: 360,
            },
        )?;
        assert_eq!(estimates.source_bytes, 1_244_160_000);
        assert_eq!(estimates.target_bytes, 138_240_000);
        assert!(estimates.target_bytes < MAX_DECODED_BYTES_PER_TRACK);
        assert!(estimates.source_bytes > MAX_DECODED_BYTES_PER_TRACK);

        let rejected = enforce_decoded_budget(Path::new("in.mp4"), estimates.source_bytes);
        assert!(
            matches!(
                &rejected,
                Err(PipelineError::DecodeFailed { reason, .. })
                    if reason.contains("1244160000") && reason.contains("exceeding the")
            ),
            "source estimate must be rejected by the decoded-budget preflight: {rejected:?}"
        );
        Ok(())
    }

    #[test]
    fn cpu_resize_admits_destination_growth_before_filtering() {
        use crate::filter_hook::Yuv420Source;

        struct GrowOnlyFilter {
            width: u32,
            height: u32,
        }

        impl SpatialFilter for GrowOnlyFilter {
            type State = ();

            fn new_state(&self) -> Self::State {}

            fn is_active(&self) -> bool {
                true
            }

            fn target_dimensions(
                &self,
                _width: u32,
                _height: u32,
            ) -> Result<(u32, u32), PipelineError> {
                Ok((self.width, self.height))
            }

            fn filter_yuv420(
                &self,
                _state: &mut Self::State,
                _dst: &mut Yuv420Destination,
                _src: Yuv420Source<'_>,
            ) -> Result<(), PipelineError> {
                Err(PipelineError::SpatialFilterFailed {
                    reason: "filter must not run above the decoded budget".to_owned(),
                })
            }
        }

        // A 2048x2048 source frame holds 6,291,456 plane bytes; the resolved
        // 26680x26680 target needs 1,067,733,600. Each fits the 1 GiB budget
        // alone, but both are live when the filter grows the destination.
        let (width, height) = (2_048_u32, 2_048_u32);
        let y_len = usize::try_from(width).unwrap_or(0) * usize::try_from(height).unwrap_or(0);
        let chroma_len = y_len / 4;
        let mut frames = vec![Yuv420Frame {
            width,
            height,
            y: vec![0_u8; y_len],
            u: vec![0_u8; chroma_len],
            v: vec![0_u8; chroma_len],
            pts_us: 0,
            duration_us: 20_000,
            color: YuvColor::default(),
        }];
        let filter = GrowOnlyFilter {
            width: 26_680,
            height: 26_680,
        };
        let rejected = scale_yuv420_frames(Path::new("in.mp4"), &mut frames, &filter, &mut ());
        assert!(
            matches!(
                &rejected,
                Err(PipelineError::DecodeFailed { reason, .. })
                    if reason.contains("exceeding the")
            ),
            "the pre-resize guard must reject the combined live set: {rejected:?}"
        );
    }

    #[test]
    fn spatial_filter_scales_cpu_decoded_video_frames() -> Result<(), PipelineError> {
        use crate::filter_hook::tests::TargetFilter;

        let dir = temp_dir("spatial-cpu-video")?;
        let source = dir.join("in.mp4");
        let target = dir.join("out.mp4");
        let mode = VideoEncodeMode::CpuH264 {
            rate_control: VideoRateControl::DEFAULT,
        };
        make_source(
            &source,
            VideoContainerFormat::Mp4,
            mode,
            TargetAudioCodec::Aac,
        )?;
        let plan = VideoTranscodePlan::new(
            vec![
                VideoTranscodeItem::new(
                    source.clone(),
                    target.clone(),
                    VideoContainerFormat::Mp4,
                    VideoContainerFormat::Mp4,
                    streams(&source, VideoContainerFormat::Mp4)?,
                    VideoTrackAction::Encode(mode),
                    AudioTrackAction::Drop,
                    VideoDecodeMode::Cpu,
                )
                .map_err(|err| PipelineError::EncodeFailed {
                    path: target.clone(),
                    reason: err.to_string(),
                })?,
            ],
            NonZeroUsize::MIN,
        )
        .map_err(|err| PipelineError::EncodeFailed {
            path: target.clone(),
            reason: err.to_string(),
        })?;
        execute_video_transcode_batch_with_filter(
            &plan,
            &TargetFilter {
                width: 32,
                height: 24,
            },
        )?;
        let media = demux_video(&target, VideoContainerFormat::Mp4)?;
        let decoded = decode_video_track(&target, &media.tracks[0], &media.packets)?;
        assert_ne!(decoded.len(), 0);
        assert_eq!((decoded[0].width, decoded[0].height), (32, 24));
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[test]
    fn spatial_filter_scales_animation_transcode_frames() -> Result<(), PipelineError> {
        use crate::filter_hook::tests::TargetFilter;

        let dir = temp_dir("spatial-anim")?;
        let source = dir.join("in.gif");
        let target = dir.join("out.webp");
        make_animation_source(&source, VideoContainerFormat::Gif, 64, 48, 4)?;
        let plan = VideoTranscodePlan::new(
            vec![
                VideoTranscodeItem::new(
                    source.clone(),
                    target.clone(),
                    VideoContainerFormat::Gif,
                    VideoContainerFormat::Webp,
                    streams(&source, VideoContainerFormat::Gif)?,
                    VideoTrackAction::Encode(VideoEncodeMode::CpuWebp {
                        quality: VideoQuality::DEFAULT,
                    }),
                    AudioTrackAction::Drop,
                    VideoDecodeMode::Cpu,
                )
                .map_err(|err| PipelineError::EncodeFailed {
                    path: target.clone(),
                    reason: err.to_string(),
                })?,
            ],
            NonZeroUsize::MIN,
        )
        .map_err(|err| PipelineError::EncodeFailed {
            path: target.clone(),
            reason: err.to_string(),
        })?;
        execute_video_transcode_batch_with_filter(
            &plan,
            &TargetFilter {
                width: 32,
                height: 24,
            },
        )?;
        let mut dimensions = Vec::new();
        crate::video_anim::decode_webp_frames_streaming_pixels(&target, |info, _pixels| {
            dimensions.push((info.width, info.height));
            Ok(())
        })?;
        assert_ne!(dimensions.len(), 0);
        assert!(dimensions.iter().all(|&(w, h)| (w, h) == (32, 24)));
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[test]
    fn spatial_filter_scales_extracted_frames() -> Result<(), PipelineError> {
        use crate::filter_hook::tests::TargetFilter;

        let dir = temp_dir("spatial-frames")?;
        let source = dir.join("in.mp4");
        let out_dir = dir.join("frames");
        make_source(
            &source,
            VideoContainerFormat::Mp4,
            VideoEncodeMode::CpuH264 {
                rate_control: VideoRateControl::DEFAULT,
            },
            TargetAudioCodec::Aac,
        )?;
        let format = ImageOutputFormat::Png;
        let plan = FrameExtractionPlan::new(
            source.clone(),
            VideoContainerFormat::Mp4,
            None,
            out_dir.clone(),
            format,
            ImageExecutionMode::resolve_cpu(format, None).map_err(|err| {
                PipelineError::EncodeFailed {
                    path: out_dir.clone(),
                    reason: err.to_string(),
                }
            })?,
            FrameSelection::All,
            FrameRange::new(0, None).map_err(|err| PipelineError::EncodeFailed {
                path: out_dir.clone(),
                reason: err.to_string(),
            })?,
            NonZeroUsize::MIN,
        )
        .map_err(|err| PipelineError::EncodeFailed {
            path: out_dir.clone(),
            reason: err.to_string(),
        })?;
        let report = crate::execute_frame_extraction_with_filter(
            &plan,
            &TargetFilter {
                width: 32,
                height: 24,
            },
        )?;
        assert!(
            report.frames_extracted().get() > 0,
            "no frames were extracted"
        );
        let first = out_dir.join("frame_000001.png");
        let decoder = fc_png::Decoder::new(std::io::BufReader::new(File::open(&first).map_err(
            |source| PipelineError::Io {
                path: first.clone(),
                source,
            },
        )?));
        let reader = decoder
            .read_info()
            .map_err(|err| PipelineError::DecodeFailed {
                path: first.clone(),
                reason: err.to_string(),
            })?;
        assert_eq!((reader.info().width, reader.info().height), (32, 24));
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[cfg(feature = "nvenc")]
    #[test]
    fn spatial_filter_is_rejected_on_nvdec_zero_copy() -> Result<(), PipelineError> {
        use crate::filter_hook::tests::TargetFilter;

        let dir = temp_dir("spatial-nvdec-reject")?;
        let source = dir.join("in.mp4");
        let target = dir.join("out.mp4");
        let mode = VideoEncodeMode::NvencH264 {
            rate_control: VideoRateControl::DEFAULT,
        };
        make_source(
            &source,
            VideoContainerFormat::Mp4,
            VideoEncodeMode::CpuH264 {
                rate_control: VideoRateControl::DEFAULT,
            },
            TargetAudioCodec::Aac,
        )?;
        let plan = VideoTranscodePlan::new(
            vec![
                VideoTranscodeItem::new(
                    source.clone(),
                    target.clone(),
                    VideoContainerFormat::Mp4,
                    VideoContainerFormat::Mp4,
                    streams(&source, VideoContainerFormat::Mp4)?,
                    VideoTrackAction::Encode(mode),
                    AudioTrackAction::Drop,
                    VideoDecodeMode::Nvdec,
                )
                .map_err(|err| PipelineError::EncodeFailed {
                    path: target.clone(),
                    reason: err.to_string(),
                })?,
            ],
            NonZeroUsize::MIN,
        )
        .map_err(|err| PipelineError::EncodeFailed {
            path: target.clone(),
            reason: err.to_string(),
        })?;
        let result = execute_video_transcode_batch_with_filter(
            &plan,
            &TargetFilter {
                width: 32,
                height: 24,
            },
        );
        assert!(matches!(
            result,
            Err(PipelineError::SpatialFilterFailed { .. })
        ));
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    struct CountingSpatialFilter {
        width: u32,
        height: u32,
        calls: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl SpatialFilter for CountingSpatialFilter {
        type State = ();

        fn new_state(&self) -> Self::State {}

        fn is_active(&self) -> bool {
            true
        }

        fn target_dimensions(
            &self,
            _width: u32,
            _height: u32,
        ) -> Result<(u32, u32), PipelineError> {
            Ok((self.width, self.height))
        }

        fn filter_yuv420(
            &self,
            _state: &mut Self::State,
            dst: &mut Yuv420Destination,
            src: Yuv420Source<'_>,
        ) -> Result<(), PipelineError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let width = usize::try_from(self.width).unwrap_or(0);
            let height = usize::try_from(self.height).unwrap_or(0);
            let y_len = width.saturating_mul(height);
            dst.y.resize(y_len, 0);
            dst.u.resize(y_len / 4, 0);
            dst.v.resize(y_len / 4, 0);
            dst.width = self.width;
            dst.height = self.height;
            let _ = src;
            Ok(())
        }

        fn filter_packed(
            &self,
            _state: &mut Self::State,
            dst: &mut Vec<u8>,
            src: crate::filter_hook::PackedSource<'_>,
        ) -> Result<crate::filter_hook::PackedFilterResult, PipelineError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let channels = match src.format {
                crate::filter_hook::PackedFormat::L8 => 1,
                crate::filter_hook::PackedFormat::La8 => 2,
                crate::filter_hook::PackedFormat::Rgb8 => 3,
                crate::filter_hook::PackedFormat::Rgba8 => 4,
            };
            let len = usize::try_from(self.width)
                .unwrap_or(0)
                .saturating_mul(usize::try_from(self.height).unwrap_or(0))
                .saturating_mul(channels);
            dst.resize(len, 0);
            Ok(crate::filter_hook::PackedFilterResult {
                width: self.width,
                height: self.height,
                format: src.format,
                byte_len: len,
            })
        }
    }

    /// A `MediaCodec` zero-copy plan with a real spatial filter must fail at the
    /// batch gate with an explicit domain error, never a silent CPU fallback.
    #[test]
    fn mediacodec_zero_copy_plan_rejects_active_spatial_filter() -> Result<(), PipelineError> {
        let stream = VideoStreamInfo::new(
            VideoCodec::H264,
            VideoStreamKind::Video,
            Some(1920),
            Some(1080),
            None,
            None,
            1,
            US_TIMESCALE,
            None,
            None,
        );
        let item = VideoTranscodeItem::new(
            PathBuf::from("source.mp4"),
            PathBuf::from("target.mp4"),
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Mp4,
            vec![stream],
            VideoTrackAction::Encode(VideoEncodeMode::MediaCodecH264 {
                rate_control: VideoRateControl::DEFAULT,
            }),
            AudioTrackAction::Drop,
            VideoDecodeMode::MediaCodec,
        )
        .map_err(PipelineError::InvalidDomain)?;
        let plan = VideoTranscodePlan::new(vec![item], NonZeroUsize::MIN)
            .map_err(PipelineError::InvalidDomain)?;
        let filter = CountingSpatialFilter {
            width: 640,
            height: 360,
            calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        };
        let ctx = ExecutionContext::desktop_default();
        let result = execute_video_transcode_batch_with_all_filters_and_context(
            &plan,
            &filter,
            &NoopTemporalFilter,
            &NoopAudioPcmFilter,
            &ctx,
        );
        assert!(matches!(
            result,
            Err(PipelineError::InvalidDomain(
                DomainError::UnsupportedVideoPipeline { .. }
            ))
        ));
        assert_eq!(filter.calls.load(Ordering::Relaxed), 0);
        Ok(())
    }

    /// An active temporal filter on `MediaCodec` Surface decode must fail at the
    /// batch gate with an explicit temporal error, never a CPU re-decode.
    #[test]
    fn mediacodec_zero_copy_plan_rejects_active_temporal_filter() -> Result<(), PipelineError> {
        let stream = VideoStreamInfo::new(
            VideoCodec::H264,
            VideoStreamKind::Video,
            Some(1920),
            Some(1080),
            None,
            None,
            1,
            US_TIMESCALE,
            None,
            None,
        );
        let item = VideoTranscodeItem::new(
            PathBuf::from("source.mp4"),
            PathBuf::from("target.mp4"),
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Mp4,
            vec![stream],
            VideoTrackAction::Encode(VideoEncodeMode::MediaCodecH264 {
                rate_control: VideoRateControl::DEFAULT,
            }),
            AudioTrackAction::Drop,
            VideoDecodeMode::MediaCodec,
        )
        .map_err(PipelineError::InvalidDomain)?;
        let plan = VideoTranscodePlan::new(vec![item], NonZeroUsize::MIN)
            .map_err(PipelineError::InvalidDomain)?;
        let temporal = CountingTemporalFilter {
            keep_every: 1,
            duplicates: 1,
            fps: RationalFps::new(30, 1)?,
        };
        let ctx = ExecutionContext::desktop_default();
        let result = execute_video_transcode_batch_with_all_filters_and_context(
            &plan,
            &NoopSpatialFilter,
            &temporal,
            &NoopAudioPcmFilter,
            &ctx,
        );
        assert!(matches!(
            result,
            Err(PipelineError::TemporalFilterFailed { .. })
        ));
        Ok(())
    }

    /// A `MediaCodec` batch must fail before the generic path demuxes or even
    /// opens the source: a nonexistent source proves no file I/O was attempted.
    #[test]
    fn mediacodec_video_output_is_rejected_before_source_demux() -> Result<(), PipelineError> {
        let stream = VideoStreamInfo::new(
            VideoCodec::H264,
            VideoStreamKind::Video,
            Some(1920),
            Some(1080),
            None,
            None,
            1,
            US_TIMESCALE,
            None,
            None,
        );
        let item = VideoTranscodeItem::new(
            PathBuf::from("does-not-exist.mp4"),
            PathBuf::from("target.mp4"),
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Mp4,
            vec![stream],
            VideoTrackAction::Encode(VideoEncodeMode::MediaCodecH264 {
                rate_control: VideoRateControl::DEFAULT,
            }),
            AudioTrackAction::Drop,
            VideoDecodeMode::MediaCodec,
        )
        .map_err(PipelineError::InvalidDomain)?;
        let plan = VideoTranscodePlan::new(vec![item], NonZeroUsize::MIN)
            .map_err(PipelineError::InvalidDomain)?;
        let ctx = ExecutionContext::desktop_default();
        assert!(matches!(
            execute_video_transcode_batch_with_all_filters_and_context(
                &plan,
                &NoopSpatialFilter,
                &NoopTemporalFilter,
                &NoopAudioPcmFilter,
                &ctx,
            ),
            Err(PipelineError::BackendNotImplemented(HardwareBackend::Gpu(
                GpuBackend::MediaCodec
            )))
        ));
        Ok(())
    }

    /// Mock temporal filter: `keep_every` decides how many source frames
    /// survive, `duplicates` how many output frames each kept frame produces.
    struct CountingTemporalFilter {
        keep_every: u32,
        duplicates: u32,
        fps: RationalFps,
    }

    impl VideoTemporalFilter for CountingTemporalFilter {
        type State = u32;

        fn new_state_for_fps(&self, _src_fps: RationalFps) -> Result<Self::State, PipelineError> {
            Ok(0)
        }

        fn is_active(&self) -> bool {
            true
        }

        fn output_fps(&self, _src_fps: RationalFps) -> Result<RationalFps, PipelineError> {
            Ok(self.fps)
        }

        fn next_frame(
            &self,
            state: &mut Self::State,
            pts_us: i64,
            duration_us: u64,
        ) -> Result<TemporalEmission, PipelineError> {
            let index = *state;
            *state = state.saturating_add(1);
            let kept = self.keep_every == 0 || index % self.keep_every == 0;
            let count = if kept { self.duplicates } else { 0 };
            Ok(TemporalEmission::with_explicit(
                u64::from(index),
                count,
                self.fps,
                pts_us,
                duration_us,
            ))
        }
    }

    fn temporal_plan(
        source: PathBuf,
        target: PathBuf,
        input: VideoContainerFormat,
        output: VideoContainerFormat,
        mode: VideoEncodeMode,
    ) -> Result<VideoTranscodePlan, PipelineError> {
        let stream_infos = streams(&source, input)?;
        let item = VideoTranscodeItem::new(
            source,
            target,
            input,
            output,
            stream_infos,
            VideoTrackAction::Encode(mode),
            AudioTrackAction::Drop,
            VideoDecodeMode::Cpu,
        )
        .map_err(|err| PipelineError::EncodeFailed {
            path: PathBuf::new(),
            reason: err.to_string(),
        })?;
        VideoTranscodePlan::new(vec![item], NonZeroUsize::MIN).map_err(|err| {
            PipelineError::EncodeFailed {
                path: PathBuf::new(),
                reason: err.to_string(),
            }
        })
    }

    #[test]
    fn temporal_drop_runs_before_scale_and_duplicates_are_scaled_once() -> Result<(), PipelineError>
    {
        let mode = VideoEncodeMode::CpuH264 {
            rate_control: VideoRateControl::DEFAULT,
        };
        let fps = RationalFps::new(30, 1)?;

        // Four source frames, drop every other one: exactly two scalings.
        let dir = temp_dir("temporal-order-drop")?;
        let source = dir.join("in.mp4");
        let target = dir.join("drop.mp4");
        make_source(
            &source,
            VideoContainerFormat::Mp4,
            mode,
            TargetAudioCodec::Aac,
        )?;
        let plan = temporal_plan(
            source.clone(),
            target.clone(),
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Mp4,
            mode,
        )?;
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let spatial = CountingSpatialFilter {
            width: 32,
            height: 24,
            calls: Arc::clone(&calls),
        };
        let temporal = CountingTemporalFilter {
            keep_every: 2,
            duplicates: 1,
            fps,
        };
        let report = execute_video_transcode_batch_with_filters(&plan, &spatial, &temporal)?;
        assert_eq!(report.frames_processed(), 2);
        assert_eq!(
            calls.load(Ordering::Relaxed),
            2,
            "dropped frames were scaled"
        );

        // Four source frames, every frame duplicated once: still four scalings
        // but eight output frames with distinct timestamps.
        let dup_target = dir.join("dup.mp4");
        let dup_plan = temporal_plan(
            source.clone(),
            dup_target.clone(),
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Mp4,
            mode,
        )?;
        let dup_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let dup_spatial = CountingSpatialFilter {
            width: 32,
            height: 24,
            calls: Arc::clone(&dup_calls),
        };
        let dup_temporal = CountingTemporalFilter {
            keep_every: 0,
            duplicates: 2,
            fps,
        };
        let dup_report =
            execute_video_transcode_batch_with_filters(&dup_plan, &dup_spatial, &dup_temporal)?;
        assert_eq!(dup_report.frames_processed(), 8);
        assert_eq!(
            dup_calls.load(Ordering::Relaxed),
            4,
            "duplicated frame was scaled more than once"
        );
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[test]
    fn temporal_filter_applies_to_animation_output() -> Result<(), PipelineError> {
        let dir = temp_dir("temporal-animation")?;
        let source = dir.join("in.gif");
        let target = dir.join("out.webp");
        make_animation_source(&source, VideoContainerFormat::Gif, 64, 48, 4)?;
        let mode = VideoEncodeMode::CpuWebp {
            quality: VideoQuality::DEFAULT,
        };
        let plan = temporal_plan(
            source.clone(),
            target.clone(),
            VideoContainerFormat::Gif,
            VideoContainerFormat::Webp,
            mode,
        )?;
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let spatial = CountingSpatialFilter {
            width: 32,
            height: 24,
            calls: Arc::clone(&calls),
        };
        let temporal = CountingTemporalFilter {
            keep_every: 2,
            duplicates: 1,
            fps: RationalFps::new(10, 1)?,
        };
        let report = execute_video_transcode_batch_with_filters(&plan, &spatial, &temporal)?;
        assert_eq!(report.frames_processed(), 2);
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        let mut durations = Vec::new();
        crate::video_anim::decode_webp_frames_streaming_pixels(&target, |info, _| {
            durations.push(info.duration_us);
            Ok(())
        })?;
        assert_eq!(durations.len(), 2);
        assert!(durations.iter().all(|&duration| duration == 100_000));
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[test]
    fn temporal_filter_rejects_video_stream_copy() -> Result<(), PipelineError> {
        let dir = temp_dir("temporal-copy-reject")?;
        let source = dir.join("in.mp4");
        let mode = VideoEncodeMode::CpuH264 {
            rate_control: VideoRateControl::DEFAULT,
        };
        make_source(
            &source,
            VideoContainerFormat::Mp4,
            mode,
            TargetAudioCodec::Aac,
        )?;
        let item = VideoTranscodeItem::new(
            source.clone(),
            dir.join("out.mp4"),
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Mp4,
            streams(&source, VideoContainerFormat::Mp4)?,
            VideoTrackAction::Copy,
            AudioTrackAction::Drop,
            VideoDecodeMode::Cpu,
        )
        .map_err(|err| PipelineError::EncodeFailed {
            path: source.clone(),
            reason: err.to_string(),
        })?;
        let plan = VideoTranscodePlan::new(vec![item], NonZeroUsize::MIN).map_err(|err| {
            PipelineError::EncodeFailed {
                path: source.clone(),
                reason: err.to_string(),
            }
        })?;
        let temporal = CountingTemporalFilter {
            keep_every: 0,
            duplicates: 1,
            fps: RationalFps::new(30, 1)?,
        };
        let rejected =
            execute_video_transcode_batch_with_filters(&plan, &NoopSpatialFilter, &temporal);
        assert!(
            matches!(rejected, Err(PipelineError::TemporalFilterFailed { .. })),
            "stream copy must not silently ignore an active temporal filter"
        );
        // The same copy is legal with the default (inactive) temporal filter.
        let copied = execute_video_transcode_batch(&plan)?;
        assert_eq!(copied.frames_processed(), 0);
        let copied_output_exists =
            dir.join("out.mp4")
                .try_exists()
                .map_err(|source_err| PipelineError::Io {
                    path: dir.clone(),
                    source: source_err,
                })?;
        assert!(
            copied_output_exists,
            "copy must still be legal when no filter is active"
        );
        fs::remove_dir_all(&dir).map_err(|source| PipelineError::Io {
            path: dir.clone(),
            source,
        })?;
        Ok(())
    }

    #[test]
    fn temporal_speed_trims_edit_hidden_frames_before_clock() -> Result<(), PipelineError> {
        let path = Path::new("h264-edit-temporal.mp4");
        let frames: Vec<Yuv420Frame> = (0..4_u8)
            .map(|idx| Yuv420Frame {
                width: 32,
                height: 32,
                y: vec![40_u8.saturating_add(idx * 40); 32 * 32],
                u: vec![128; 16 * 16],
                v: vec![128; 16 * 16],
                pts_us: i64::from(idx) * 40_000,
                duration_us: 40_000,
                color: YuvColor::default(),
            })
            .collect();
        let stream = encode_video_cpu(
            path,
            &frames,
            VideoEncodeMode::CpuH264 {
                rate_control: VideoRateControl::DEFAULT,
            },
            0,
        )?;
        let mut track = stream.track.clone();
        // The first reference picture at 0 ms is hidden; visible span starts
        // at 40 ms and clips the last frame to 10 ms.
        track.presentation_edit = Some(TrackPresentation {
            start_us: 40_000,
            duration_us: Some(50_000),
        });
        let temporal = CountingTemporalFilter {
            keep_every: 0,
            duplicates: 1,
            fps: RationalFps::new(25, 1)?,
        };
        let kept = decode_temporal_frames(
            path,
            &track,
            &stream.packets,
            &NoopSpatialFilter,
            &temporal,
            &fastconv_domain::ResourceBudget::desktop_default(),
            0,
        )?;
        assert_eq!(
            kept.len(),
            2,
            "the hidden reference frame must not reach the temporal clock"
        );
        // The edit only gates visibility; the clock sees file-relative PTS.
        assert_eq!(kept[0].pts_us, 40_000);
        assert_eq!(kept[0].duration_us, 40_000);
        assert_eq!(kept[1].pts_us, 80_000);
        assert_eq!(kept[1].duration_us, 10_000);
        Ok(())
    }

    /// Streams hundreds of frames with a kept audio track through the CPU
    /// video encoder and verifies every output frame still decodes cleanly.
    #[test]
    fn streaming_cpu_video_transcode_keeps_every_frame_with_audio() -> Result<(), PipelineError> {
        let dir = temp_dir("streaming-av-sync")?;
        let source = dir.join("source.mkv");
        let target = dir.join("target.mkv");
        let mode = VideoEncodeMode::CpuH264 {
            rate_control: VideoRateControl::DEFAULT,
        };
        make_source_with_frames(
            &source,
            VideoContainerFormat::Mkv,
            mode,
            TargetAudioCodec::Aac,
            260,
        )?;
        let report = transcode(
            &source,
            &target,
            VideoContainerFormat::Mkv,
            VideoContainerFormat::Mkv,
            VideoTrackAction::Encode(mode),
            AudioTrackAction::Copy,
        )?;
        assert_eq!(report.frames_processed(), 260);
        let media = demux_video(&target, VideoContainerFormat::Mkv)?;
        assert!(media.tracks.iter().any(|track| track.codec.is_audio()));
        let index = media
            .tracks
            .iter()
            .position(|track| track.codec.is_video())
            .ok_or_else(|| decode_error(&target, "no video track in output"))?;
        let packets: Vec<ContainerPacket> = media
            .packets
            .iter()
            .filter(|packet| packet.track == index)
            .cloned()
            .collect();
        let decoded = decode_video_track(&target, &media.tracks[index], &packets)?;
        assert_eq!(decoded.len(), 260, "every streamed frame must roundtrip");
        for (frame, packet) in decoded.iter().zip(&packets) {
            assert_ne!(frame.y.len(), 0);
            assert_eq!(packet.dts, packet.pts, "CPU video has no reorder delay");
        }
        Ok(())
    }

    /// Temporal drops, duplication and spatial scaling all flow through the
    /// streamed frame path; a mid-stream trim that keeps nothing is rejected.
    #[test]
    fn streaming_cpu_video_transcode_applies_temporal_and_spatial_filters()
    -> Result<(), PipelineError> {
        let dir = temp_dir("streaming-temporal")?;
        let source = dir.join("source.mkv");
        let target = dir.join("target.mkv");
        let mode = VideoEncodeMode::CpuVp9 {
            rate_control: VideoRateControl::DEFAULT,
        };
        make_source_with_frames(
            &source,
            VideoContainerFormat::Mkv,
            mode,
            TargetAudioCodec::Aac,
            260,
        )?;
        let plan = temporal_plan(
            source.clone(),
            target.clone(),
            VideoContainerFormat::Mkv,
            VideoContainerFormat::Mkv,
            mode,
        )?;
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let spatial = CountingSpatialFilter {
            width: 32,
            height: 24,
            calls: Arc::clone(&calls),
        };
        let temporal = CountingTemporalFilter {
            keep_every: 2,
            duplicates: 2,
            fps: RationalFps::new(25, 1)?,
        };
        let report = execute_video_transcode_batch_with_filters(&plan, &spatial, &temporal)?;
        assert_eq!(report.frames_processed(), 260);
        assert_eq!(
            calls.load(Ordering::Relaxed),
            130,
            "drops must precede the filter"
        );
        let media = demux_video(&target, VideoContainerFormat::Mkv)?;
        let index = media
            .tracks
            .iter()
            .position(|track| track.codec.is_video())
            .ok_or_else(|| decode_error(&target, "no video track in output"))?;
        let packets: Vec<ContainerPacket> = media
            .packets
            .iter()
            .filter(|packet| packet.track == index)
            .cloned()
            .collect();
        let decoded = decode_video_track(&target, &media.tracks[index], &packets)?;
        assert_eq!(decoded.len(), 260);
        for frame in &decoded {
            assert_eq!((frame.width, frame.height), (32, 24));
        }
        Ok(())
    }

    /// Without a temporal filter the source edit belongs on the output track;
    /// trimming decoded frames here would apply it a second time.
    #[test]
    fn streaming_cpu_preserves_presentation_edit_without_temporal_filter()
    -> Result<(), PipelineError> {
        let dir = temp_dir("streaming-edit-no-temporal")?;
        let source = dir.join("source.mp4");
        let target = dir.join("target.mp4");
        // 80 ms empty edit with media starting at 40 ms: the first two packets
        // are decode preroll outside the visible interval.
        let video_edit = fc_containr::EditList {
            movie_timescale: US_TIMESCALE,
            entries: vec![
                fc_containr::EditEntry {
                    segment_duration: 80_000,
                    media_time: fc_containr::EditEntry::EMPTY_MEDIA_TIME,
                    media_rate: fc_containr::EditEntry::NORMAL_RATE,
                },
                fc_containr::EditEntry {
                    segment_duration: 160_000,
                    media_time: 40_000,
                    media_rate: fc_containr::EditEntry::NORMAL_RATE,
                },
            ],
        };
        write_edited_h264_aac_mp4(&source, &video_edit)?;

        let mode = VideoEncodeMode::CpuH264 {
            rate_control: VideoRateControl::DEFAULT,
        };
        let plan = temporal_plan(
            source.clone(),
            target.clone(),
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Mp4,
            mode,
        )?;
        let report = execute_video_transcode_batch_with_filters(
            &plan,
            &NoopSpatialFilter,
            &NoopTemporalFilter,
        )?;

        let source_media = demux_video(&source, VideoContainerFormat::Mp4)?;
        let source_index = source_media
            .tracks
            .iter()
            .position(|track| track.codec.is_video())
            .ok_or_else(|| decode_error(&source, "no video track in source"))?;
        let source_edit = source_media.tracks[source_index].presentation_edit;
        assert!(
            source_edit.is_some_and(|edit| edit.start_us > 0),
            "fixture must carry a non-zero presentation edit"
        );
        let source_packets: Vec<ContainerPacket> = source_media
            .packets
            .iter()
            .filter(|packet| packet.track == source_index)
            .cloned()
            .collect();
        // Non-temporal decoding must see every source packet: trimming here
        // would apply the edit a second time on top of the output edit list.
        let expected =
            decode_video_track(&source, &source_media.tracks[source_index], &source_packets)?.len();
        assert!(expected > 0);

        // Every decoded frame (including the hidden preroll) must survive: the
        // edit is still attached to the output track for playback.
        assert_eq!(
            report.frames_processed(),
            u64::try_from(expected).unwrap_or(u64::MAX),
            "pre-edit frames were trimmed twice"
        );
        let media = demux_video(&target, VideoContainerFormat::Mp4)?;
        let index = media
            .tracks
            .iter()
            .position(|track| track.codec.is_video())
            .ok_or_else(|| decode_error(&target, "no video track in output"))?;
        let packet_count = media
            .packets
            .iter()
            .filter(|packet| packet.track == index)
            .count();
        assert_eq!(packet_count, expected, "output lost hidden preroll frames");
        assert!(
            media.tracks[index].presentation_edit.is_some(),
            "presentation edit must be retained on the output track"
        );
        fs::remove_dir_all(&dir).map_err(|source_err| PipelineError::Io {
            path: dir.clone(),
            source: source_err,
        })?;
        Ok(())
    }

    /// Trim + 1.5x clock used to prove the lead-in comes from emitted PTS.
    struct TrimSpeedFilter {
        fps: RationalFps,
    }

    impl VideoTemporalFilter for TrimSpeedFilter {
        type State = u64;

        fn new_state_for_fps(&self, _src_fps: RationalFps) -> Result<Self::State, PipelineError> {
            Ok(0)
        }

        fn is_active(&self) -> bool {
            true
        }

        fn trim(&self) -> Option<TrimRange> {
            TrimRange::parse("0.03..1.0").ok()
        }

        fn output_fps(&self, _src_fps: RationalFps) -> Result<RationalFps, PipelineError> {
            Ok(self.fps)
        }

        fn effective_speed(&self, _src_fps: RationalFps) -> Result<f64, PipelineError> {
            Ok(1.5)
        }

        fn next_frame(
            &self,
            state: &mut Self::State,
            pts_us: i64,
            duration_us: u64,
        ) -> Result<TemporalEmission, PipelineError> {
            let index = *state;
            *state = state.saturating_add(1);
            // 30 ms falls between the 20 ms-spaced fixture frames, so the first
            // kept frame carries a nonzero lead-in. A test that lands exactly
            // on a frame boundary cannot tell a restored lead-in from zero.
            let trim_start = 30_000_i64;
            if pts_us < trim_start {
                return Ok(TemporalEmission::new(index, 0, self.fps));
            }
            // 1.5x: output time = (source time - trim start) * 2 / 3.
            let scaled = pts_us.saturating_sub(trim_start).saturating_mul(2) / 3;
            Ok(TemporalEmission::with_explicit(
                index,
                1,
                self.fps,
                scaled,
                duration_us,
            ))
        }
    }

    /// Declares speed-sync support and forwards PCM unchanged so the audio
    /// track survives the retiming path and can be compared at the start.
    struct PassThroughAudioFilter;

    impl AudioPcmFilter for PassThroughAudioFilter {
        type State = ();

        fn is_active(&self) -> bool {
            true
        }

        fn supports_speed_sync(&self) -> bool {
            true
        }

        fn new_state(
            &self,
            _sample_rate: u32,
            _channels: u16,
            _speed_override: Option<f64>,
        ) -> Result<Self::State, PipelineError> {
            Ok(())
        }

        fn push(
            &self,
            _state: &mut Self::State,
            pcm: &[f32],
            out: &mut Vec<f32>,
        ) -> Result<(), PipelineError> {
            out.extend_from_slice(pcm);
            Ok(())
        }

        fn finish(
            &self,
            _state: &mut Self::State,
            _out: &mut Vec<f32>,
        ) -> Result<(), PipelineError> {
            Ok(())
        }
    }

    /// One second of audio so a 30 ms trim still leaves whole AAC frames.
    fn make_source_with_long_audio(
        source: &Path,
        mode: VideoEncodeMode,
    ) -> Result<(), PipelineError> {
        let encoded_video = encode_video_cpu(source, &frames(40), mode, 0)?;
        let (audio_track, mut audio_packets) = encode_audio_track(
            source,
            &sine(48_000, 48_000, 2),
            48_000,
            2,
            TargetAudioCodec::Aac,
            default_config(TargetAudioCodec::Aac),
        )?;
        for packet in &mut audio_packets {
            packet.track = 1;
        }
        let media = ContainerMedia {
            tracks: vec![encoded_video.track, audio_track],
            packets: encoded_video
                .packets
                .into_iter()
                .chain(audio_packets)
                .collect(),
        };
        let file = File::create(source).map_err(|source_err| PipelineError::Io {
            path: source.to_path_buf(),
            source: source_err,
        })?;
        mux_video(&file, source, VideoContainerFormat::Mp4, &media)?;
        drop(file);
        Ok(())
    }

    /// A trim clock already emits trim-relative PTS. The encoder's zero-based
    /// lead-in correction must use that emitted PTS, not the raw source PTS.
    #[test]
    fn streaming_cpu_trim_and_speed_uses_emitted_first_pts() -> Result<(), PipelineError> {
        let dir = temp_dir("streaming-trim-speed")?;
        let source = dir.join("source.mp4");
        let target = dir.join("target.mp4");
        let mode = VideoEncodeMode::CpuH264 {
            rate_control: VideoRateControl::DEFAULT,
        };
        make_source_with_long_audio(&source, mode)?;
        let item = VideoTranscodeItem::new(
            source.clone(),
            target.clone(),
            VideoContainerFormat::Mp4,
            VideoContainerFormat::Mp4,
            streams(&source, VideoContainerFormat::Mp4)?,
            VideoTrackAction::Encode(mode),
            AudioTrackAction::Encode(default_config(TargetAudioCodec::Aac)),
            VideoDecodeMode::Cpu,
        )
        .map_err(|err| PipelineError::RemuxFailed {
            path: target.clone(),
            reason: err.to_string(),
        })?;
        let plan = VideoTranscodePlan::new(vec![item], NonZeroUsize::MIN).map_err(|err| {
            PipelineError::RemuxFailed {
                path: target.clone(),
                reason: err.to_string(),
            }
        })?;
        let temporal = TrimSpeedFilter {
            fps: RationalFps::new(75, 1)?,
        };
        let audio_filter = PassThroughAudioFilter;
        execute_video_transcode_batch_with_all_filters(
            &plan,
            &NoopSpatialFilter,
            &temporal,
            &audio_filter,
        )?;

        let media = demux_video(&target, VideoContainerFormat::Mp4)?;
        let video_index = media
            .tracks
            .iter()
            .position(|track| track.codec.is_video())
            .ok_or_else(|| decode_error(&target, "no video track in output"))?;
        let audio_index = media
            .tracks
            .iter()
            .position(|track| track.codec.is_audio())
            .ok_or_else(|| decode_error(&target, "no audio track in output"))?;
        let first_video_pts = media
            .packets
            .iter()
            .filter(|packet| packet.track == video_index)
            .map(|packet| packet.pts)
            .min()
            .unwrap_or(i64::MAX);
        let first_audio_pts = media
            .packets
            .iter()
            .filter(|packet| packet.track == audio_index)
            .map(|packet| packet.pts)
            .min()
            .unwrap_or(i64::MAX);
        // The trim boundary (30 ms) falls between the 20 ms-spaced frames, so
        // the first kept frame is at 40 ms. At 1.5x that is a 6.67 ms lead-in
        // over the audio start. A tolerance tighter than that offset makes a
        // silently dropped lead-in (0 us) fail instead of passing.
        let expected_lead_in_us = 6_666_i64;
        let tolerance = 500_i64;
        assert!(
            (expected_lead_in_us - tolerance..=expected_lead_in_us + tolerance)
                .contains(&first_video_pts),
            "raw trim start leaked into the video lead-in: {first_video_pts} us"
        );
        assert!(
            (expected_lead_in_us - tolerance..=expected_lead_in_us + tolerance)
                .contains(&(first_video_pts - first_audio_pts)),
            "A/V starts drifted: video {first_video_pts} us, audio {first_audio_pts} us"
        );
        fs::remove_dir_all(&dir).map_err(|source_err| PipelineError::Io {
            path: dir.clone(),
            source: source_err,
        })?;
        Ok(())
    }
}
