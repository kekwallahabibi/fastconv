//! Bounded, streaming CPU video encoder.
//!
//! Frames enter through [`CpuVideoStreamEncoder::push_frame`] as borrowed
//! planar YUV 4:2:0 views. A small recycled frame pool is the only place raw
//! pixels live; every allocation is admitted against one explicit byte cap
//! before it happens. Encoder workers own their codec context, recycle each
//! frame the instant it has been consumed, and are joined on both success and
//! failure. No raw frame ever accumulates for the length of a clip.

#[cfg(feature = "video-cpu-h264-enc")]
use std::collections::BTreeMap;
use std::collections::VecDeque;
use std::io::Write;
#[cfg(any(feature = "video-cpu-h264-enc", feature = "video-cpu-av1-enc"))]
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread;

#[cfg_attr(
    not(any(
        feature = "video-cpu-h264-enc",
        feature = "video-cpu-av1-enc",
        feature = "video-cpu-vp9-enc"
    )),
    allow(unused_imports, reason = "used by gated encoder arms and shared tests")
)]
use fastconv_domain::{VideoCodec, VideoEncodeMode, VideoQuality, VideoRateControl};
#[cfg(feature = "video-cpu-h264-enc")]
use fc_h264::{
    Encoder as H264Encoder, EncoderConfig as H264EncoderConfig, Preset as H264Preset,
    YuvPlanes as H264YuvPlanes,
};
#[cfg(feature = "video-cpu-vp9-enc")]
use fc_vp9::{Error as Vp9Error, Vp9Encoder, Vp9EncoderConfig, encoder_workspace_bytes};
#[cfg(feature = "video-cpu-av1-enc")]
use rav1e::prelude::{Config, EncoderConfig, FrameType, Rational, SpeedSettings};

#[cfg(feature = "video-cpu-h264-enc")]
use super::h264_access_units;
use super::{
    ContainerPacket, ContainerTrack, EncodedVideoStream, MJPEG_MAX_DIMENSION, MJPEG_MAX_PIXELS,
    MJPEG_PACKET_CAP, Yuv420Frame, YuvColor, decode_error, encode_error, extract_av1c_from_obu,
    extract_avcc_from_annex_b, extract_hvcc_from_annex_b, mjpeg_color, require_even,
};
use crate::PipelineError;
use crate::video_bitstream::{annex_b_to_avcc, annex_b_to_hvcc};
use crate::video_container::US_TIMESCALE;

/// Hard ceiling for all raw frames and codec working sets of one streaming
/// CPU video track. Chosen so four simultaneous full-HD tracks stay below 1 GiB.
pub(crate) const STREAMING_VIDEO_MEMORY_CAP_BYTES: u64 = 256 * 1024 * 1024;

/// Charged working set for one admitted fc-vp9 streaming encode at the
/// pipeline's fixed speed preset (6, the fast partition path): the larger
/// of the tight four-frame floor and fc-vp9's own workspace estimate,
/// plus the shared codec headroom.
#[cfg(feature = "video-cpu-vp9-enc")]
fn vp9_streaming_working_bytes(width: u32, height: u32, frame_bytes: u64) -> u64 {
    frame_bytes
        .saturating_mul(4)
        .max(encoder_workspace_bytes(width, height, 6))
        .saturating_add(CODEC_WORKING_HEADROOM_BYTES)
}

/// Headroom reserved for codec-internal state that has no published estimator
/// (`rav1e`, `fc-vp9`, `fc-jpeg-enc`). Keeping this explicit makes the cap
/// check reproducible instead of relying on luck. Four megabytes is enough for
/// their scratch buffers without falsely rejecting tight-cap streams.
#[cfg(any(feature = "video-cpu-av1-enc", feature = "video-cpu-vp9-enc"))]
const CODEC_WORKING_HEADROOM_BYTES: u64 = 4 * 1024 * 1024;

/// Compressed GOP output scratch charged per H.264 parallel worker on top of
/// `EncoderConfig::memory_estimate().total`, which already covers reference
/// frames, picture planes, MB arrays and coder state. A 60-frame 1080p60
/// Quality GOP is ~4 MiB at quality 80; 8 MiB bounds the live access units a
/// worker holds while handing a GOP back without rejecting ordinary streams.
#[cfg(feature = "video-cpu-h264-enc")]
const H264_WORKER_OUTPUT_HEADROOM_BYTES: u64 = 8 * 1024 * 1024;

/// A borrowed view of one decoded 8-bit planar 4:2:0 frame. No allocation and
/// no ownership transfer: a producer may keep the frame elsewhere while the
/// encoder copies only what it needs into its bounded pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Yuv420FrameRef<'a> {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) y: &'a [u8],
    pub(crate) u: &'a [u8],
    pub(crate) v: &'a [u8],
    pub(crate) pts_us: i64,
    pub(crate) duration_us: u64,
    pub(crate) color: YuvColor,
}

impl Yuv420Frame {
    /// Borrows this owned frame as a zero-copy [`Yuv420FrameRef`].
    pub(crate) fn as_ref(&self) -> Yuv420FrameRef<'_> {
        Yuv420FrameRef {
            width: self.width,
            height: self.height,
            y: &self.y,
            u: &self.u,
            v: &self.v,
            pts_us: self.pts_us,
            duration_us: self.duration_us,
            color: self.color,
        }
    }
}

/// Compact per-frame timing: exactly 16 bytes, independent of frame size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FrameTiming {
    pts_us: i64,
    duration_us: u64,
}

/// One encoded access unit and its keyframe flag.
type Units = Vec<(Vec<u8>, bool)>;

/// Everything a worker needs to encode one arrived frame.
struct EncodeMessage {
    frame: PooledFrame,
    timing: FrameTiming,
}

type EncoderOutput = Result<(FrameTiming, Units), PipelineError>;
#[cfg(feature = "video-cpu-h264-enc")]
type GopOutput = Result<(usize, Units, Vec<FrameTiming>), PipelineError>;

fn wide(value: usize) -> u128 {
    u128::try_from(value).unwrap_or(u128::MAX)
}

#[cfg_attr(
    all(
        feature = "video-cpu-h264-enc",
        feature = "video-cpu-av1-enc",
        feature = "video-cpu-vp9-enc"
    ),
    allow(dead_code, reason = "called only by compiled-out encoder arms")
)]
fn disabled_video_encode(path: &Path, mode: &VideoEncodeMode) -> PipelineError {
    let feature = match mode {
        VideoEncodeMode::CpuH264 { .. } => "video-cpu-h264-enc",
        VideoEncodeMode::CpuAv1 { .. } => "video-cpu-av1-enc",
        VideoEncodeMode::CpuVp9 { .. } => "video-cpu-vp9-enc",
        _ => return encode_error(path, "unsupported video encode mode"),
    };
    PipelineError::feature_disabled(path, "video encoding", feature)
}

fn budget_error(path: &Path, needed: u128, cap: u64) -> PipelineError {
    decode_error(
        path,
        format!("streaming video needs {needed} bytes, exceeding the {cap}-byte per-track budget"),
    )
}

fn effective_frame_pts(pts_us: i64, index: usize, fps_num: u32, fps_den: u32) -> i64 {
    if pts_us > i64::from(i32::MIN) {
        return pts_us;
    }
    let ticks = u64::try_from(index)
        .unwrap_or(u64::MAX)
        .saturating_mul(u64::from(fps_den))
        .saturating_mul(u64::from(US_TIMESCALE))
        / u64::from(fps_num.max(1));
    i64::try_from(ticks).unwrap_or(i64::MAX)
}

/// Checked geometry for every byte calculation in the streaming path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FrameGeometry {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) y_len: usize,
    pub(crate) chroma_len: usize,
    pub(crate) frame_bytes: u64,
}

impl FrameGeometry {
    fn new(path: &Path, width: u32, height: u32) -> Result<Self, PipelineError> {
        require_even(path, width, height)?;
        let w = usize::try_from(width)
            .map_err(|_| encode_error(path, "streaming video width exceeds usize"))?;
        let h = usize::try_from(height)
            .map_err(|_| encode_error(path, "streaming video height exceeds usize"))?;
        let y_len = w
            .checked_mul(h)
            .ok_or_else(|| encode_error(path, "streaming video luma plane size overflow"))?;
        let chroma_len = (w / 2)
            .checked_mul(h / 2)
            .ok_or_else(|| encode_error(path, "streaming video chroma plane size overflow"))?;
        let y_bytes = u64::try_from(y_len)
            .map_err(|_| encode_error(path, "streaming video luma plane exceeds u64"))?;
        let chroma_bytes = u64::try_from(chroma_len)
            .map_err(|_| encode_error(path, "streaming video chroma plane exceeds u64"))?;
        let chroma_total = chroma_bytes
            .checked_mul(2)
            .ok_or_else(|| encode_error(path, "streaming video chroma size overflow"))?;
        let frame_bytes = y_bytes
            .checked_add(chroma_total)
            .ok_or_else(|| encode_error(path, "streaming video frame size overflow"))?;
        Ok(Self {
            width,
            height,
            y_len,
            chroma_len,
            frame_bytes,
        })
    }

    fn same_dimensions(&self, width: u32, height: u32) -> bool {
        self.width == width && self.height == height
    }

    fn reject_plane_sizes(
        &self,
        path: &Path,
        src: &Yuv420FrameRef<'_>,
    ) -> Result<(), PipelineError> {
        if src.y.len() < self.y_len
            || src.u.len() < self.chroma_len
            || src.v.len() < self.chroma_len
        {
            return Err(encode_error(path, "source YUV420 plane is too small"));
        }
        Ok(())
    }
}

fn fill_frame(
    dst: &mut Yuv420Frame,
    src: Yuv420FrameRef<'_>,
    geometry: FrameGeometry,
    path: &Path,
) -> Result<(), PipelineError> {
    geometry.reject_plane_sizes(path, &src)?;
    // Clear + extend overwrites every byte already held by the recycled plane's
    // capacity: no fresh allocation and no zero-fill pass before the copy.
    dst.y.clear();
    dst.y.extend_from_slice(&src.y[..geometry.y_len]);
    dst.u.clear();
    dst.u.extend_from_slice(&src.u[..geometry.chroma_len]);
    dst.v.clear();
    dst.v.extend_from_slice(&src.v[..geometry.chroma_len]);
    dst.width = geometry.width;
    dst.height = geometry.height;
    dst.pts_us = src.pts_us;
    dst.duration_us = src.duration_us.max(1);
    dst.color = src.color;
    Ok(())
}

/// Clone-free borrow of the pooled frame, returned to the pool by `Drop` even
/// if a worker unwinds.
pub(crate) struct PooledFrame {
    frame: Option<Yuv420Frame>,
    pool: Yuv420FramePool,
}

impl PooledFrame {
    pub(crate) fn frame(&self) -> Option<&Yuv420Frame> {
        self.frame.as_ref()
    }

    fn frame_mut(&mut self) -> Option<&mut Yuv420Frame> {
        self.frame.as_mut()
    }
}

impl Drop for PooledFrame {
    fn drop(&mut self) {
        if let Some(frame) = self.frame.take() {
            self.pool.release(frame);
        }
    }
}

#[derive(Debug)]
struct PoolState {
    idle: Vec<Yuv420Frame>,
    allocated_frames: usize,
    peak_allocated_frames: usize,
    peak_allocated_bytes: u64,
    aborted: bool,
}

#[derive(Debug, Clone, Copy)]
struct PoolLayout {
    geometry: FrameGeometry,
    max_slots: usize,
}

#[derive(Debug)]
struct PoolInner {
    state: Mutex<PoolState>,
    condvar: Condvar,
    layout: PoolLayout,
    path: PathBuf,
}

fn allocate_frame(layout: &PoolLayout, path: &Path) -> Result<Yuv420Frame, PipelineError> {
    let mut y = Vec::new();
    y.try_reserve_exact(layout.geometry.y_len)
        .map_err(|_| encode_error(path, "cannot reserve streaming frame luma plane"))?;
    y.resize(layout.geometry.y_len, 0_u8);
    let mut u = Vec::new();
    u.try_reserve_exact(layout.geometry.chroma_len)
        .map_err(|_| encode_error(path, "cannot reserve streaming frame U plane"))?;
    u.resize(layout.geometry.chroma_len, 0_u8);
    let mut v = Vec::new();
    v.try_reserve_exact(layout.geometry.chroma_len)
        .map_err(|_| encode_error(path, "cannot reserve streaming frame V plane"))?;
    v.resize(layout.geometry.chroma_len, 0_u8);
    Ok(Yuv420Frame {
        width: layout.geometry.width,
        height: layout.geometry.height,
        y,
        u,
        v,
        pts_us: 0,
        duration_us: 0,
        color: YuvColor::default(),
    })
}

/// A lazily allocated, recycled ring of raw frames. `acquire` blocks until a
/// frame is free, and `abort` wakes every blocked producer immediately.
#[derive(Debug, Clone)]
pub(crate) struct Yuv420FramePool {
    inner: Arc<PoolInner>,
}

impl Yuv420FramePool {
    pub(crate) fn new(
        path: &Path,
        geometry: FrameGeometry,
        max_slots: usize,
    ) -> Result<Self, PipelineError> {
        if max_slots == 0 {
            return Err(encode_error(
                path,
                "streaming frame pool needs at least one slot",
            ));
        }
        let layout = PoolLayout {
            geometry,
            max_slots,
        };
        Ok(Self {
            inner: Arc::new(PoolInner {
                state: Mutex::new(PoolState {
                    idle: Vec::with_capacity(max_slots),
                    allocated_frames: 0,
                    peak_allocated_frames: 0,
                    peak_allocated_bytes: 0,
                    aborted: false,
                }),
                condvar: Condvar::new(),
                layout,
                path: path.to_path_buf(),
            }),
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, PoolState> {
        self.inner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Peak number of frames the pool ever allocated at one time.
    pub(crate) fn peak_allocated_frames(&self) -> usize {
        self.lock().peak_allocated_frames
    }

    /// Peak raw frame bytes the pool ever held at one time.
    pub(crate) fn peak_allocated_bytes(&self) -> u64 {
        self.lock().peak_allocated_bytes
    }

    /// Hard upper bound on simultaneously live frames.
    pub(crate) fn max_slots(&self) -> usize {
        self.inner.layout.max_slots
    }

    pub(crate) fn acquire(&self) -> Result<PooledFrame, PipelineError> {
        let layout = self.inner.layout;
        let mut state = self.lock();
        loop {
            if state.aborted {
                return Err(encode_error(
                    &self.inner.path,
                    "streaming frame pool was aborted",
                ));
            }
            if let Some(frame) = state.idle.pop() {
                return Ok(PooledFrame {
                    frame: Some(frame),
                    pool: self.clone(),
                });
            }
            if state.allocated_frames < layout.max_slots {
                let frame = allocate_frame(&layout, &self.inner.path)?;
                state.allocated_frames = state
                    .allocated_frames
                    .checked_add(1)
                    .ok_or_else(|| encode_error(&self.inner.path, "pool frame count overflow"))?;
                state.peak_allocated_frames =
                    state.peak_allocated_frames.max(state.allocated_frames);
                let live_bytes = u64::try_from(state.allocated_frames)
                    .unwrap_or(u64::MAX)
                    .saturating_mul(layout.geometry.frame_bytes);
                state.peak_allocated_bytes = state.peak_allocated_bytes.max(live_bytes);
                return Ok(PooledFrame {
                    frame: Some(frame),
                    pool: self.clone(),
                });
            }
            state = self
                .inner
                .condvar
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    fn release(&self, mut frame: Yuv420Frame) {
        // Clear the old contents but keep the heap capacity; the next fill
        // overwrites these planes byte-for-byte with no extra zeroing.
        frame.y.clear();
        frame.u.clear();
        frame.v.clear();
        let mut state = self.lock();
        if !state.aborted && state.idle.len() < self.inner.layout.max_slots {
            state.idle.push(frame);
        }
        self.inner.condvar.notify_one();
    }

    fn abort(&self) {
        let mut state = self.lock();
        state.aborted = true;
        self.inner.condvar.notify_all();
    }
}

/// Sets an abort flag on drop so a panicking worker never leaves a sibling
/// blocked on a channel. Disarmed on the clean exit path.
#[derive(Debug, Clone)]
struct AbortFlag(Arc<AtomicBool>);

impl AbortFlag {
    fn new() -> Self {
        Self(Arc::new(AtomicBool::new(false)))
    }

    fn set(&self) {
        self.0.store(true, Ordering::Release);
    }

    fn is_set(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

struct AbortGuard {
    flag: AbortFlag,
    armed: bool,
}

impl AbortGuard {
    fn new(flag: AbortFlag) -> Self {
        Self { flag, armed: true }
    }
}

impl Drop for AbortGuard {
    fn drop(&mut self) {
        if self.armed {
            self.flag.set();
        }
    }
}

/// Builds packets with only 16 bytes of retained metadata per frame. All
/// Annex-B conversion and configuration extraction happens at push time.
struct StreamPacketAssembler {
    path: PathBuf,
    track_index: usize,
    codec: VideoCodec,
    width: u32,
    height: u32,
    fps_num: u32,
    fps_den: u32,
    base_pts: i64,
    base_set: bool,
    prev_pts: Option<i64>,
    timings: Vec<FrameTiming>,
    units: Vec<(Vec<u8>, bool)>,
    config: Vec<u8>,
}

impl StreamPacketAssembler {
    fn new(
        path: &Path,
        track_index: usize,
        codec: VideoCodec,
        width: u32,
        height: u32,
        fps_num: u32,
        fps_den: u32,
    ) -> Self {
        Self {
            path: path.to_path_buf(),
            track_index,
            codec,
            width,
            height,
            fps_num,
            fps_den,
            base_pts: 0,
            base_set: false,
            prev_pts: None,
            timings: Vec::new(),
            units: Vec::new(),
            config: Vec::new(),
        }
    }

    fn push(
        &mut self,
        data: Vec<u8>,
        keyframe: bool,
        pts_us: i64,
        duration_us: u64,
    ) -> Result<(), PipelineError> {
        if data.is_empty() {
            return Err(encode_error(
                &self.path,
                "encoder produced an empty access unit",
            ));
        }
        let index = self.units.len();
        let effective_pts = effective_frame_pts(pts_us, index, self.fps_num, self.fps_den);
        if !self.base_set {
            self.base_pts = if pts_us > i64::from(i32::MIN) {
                pts_us
            } else {
                0
            };
            self.base_set = true;
        }
        if self.config.is_empty()
            && keyframe
            && let Some(config) = match self.codec {
                VideoCodec::H264 => extract_avcc_from_annex_b(&data),
                VideoCodec::Hevc => extract_hvcc_from_annex_b(&data),
                VideoCodec::Av1 => extract_av1c_from_obu(&data),
                _ => None,
            }
        {
            self.config = config;
        }
        let payload = match self.codec {
            VideoCodec::H264 => annex_b_to_avcc(&data),
            VideoCodec::Hevc => {
                annex_b_to_hvcc(&data).map_err(|reason| encode_error(&self.path, &reason))?
            }
            _ => data,
        };
        if payload.is_empty() {
            return Err(encode_error(
                &self.path,
                "encoder produced an empty access unit",
            ));
        }
        self.timings.push(FrameTiming {
            pts_us: effective_pts,
            duration_us: duration_us.max(1),
        });
        self.units.push((payload, keyframe));
        Ok(())
    }

    fn finish(self) -> Result<EncodedVideoStream, PipelineError> {
        if self.units.is_empty() {
            return Err(encode_error(
                &self.path,
                "encoder produced no video packets",
            ));
        }
        if self.timings.is_empty() || self.timings.len() != self.units.len() {
            return Err(encode_error(&self.path, "no video frames to encode"));
        }
        let track = ContainerTrack {
            codec: self.codec,
            width: u16::try_from(self.width).ok(),
            height: u16::try_from(self.height).ok(),
            channels: None,
            sample_rate: None,
            config: self.config,
            timescale: US_TIMESCALE,
            presentation_edit: None,
            pcm_format: None,
        };
        let mut packets = Vec::with_capacity(self.units.len());
        let mut prev_pts = self.prev_pts;
        for ((data, keyframe), timing) in self.units.into_iter().zip(self.timings) {
            let raw_pts = timing.pts_us.saturating_sub(self.base_pts).max(0);
            let min_step = i64::try_from(timing.duration_us).unwrap_or(1).max(1);
            let pts_us = match prev_pts {
                None => 0,
                Some(prev) => {
                    if raw_pts > prev {
                        raw_pts
                    } else {
                        prev.saturating_add(min_step)
                    }
                }
            };
            prev_pts = Some(pts_us);
            packets.push(ContainerPacket {
                track: self.track_index,
                pts: pts_us,
                dts: pts_us,
                duration: timing.duration_us,
                keyframe,
                data,
            });
        }
        Ok(EncodedVideoStream { track, packets })
    }
}

/// Bounded sink for one `MJPEG` frame: rejects the chunk that would cross the
/// packet cap instead of letting the output `Vec` grow past its admission.
struct CappedVec<'a> {
    bytes: &'a mut Vec<u8>,
    cap: usize,
}

/// Maximum output growth step: below it the buffer doubles, above it the
/// capacity advances by this much. Retained capacity (the packet assembler
/// keeps these buffers) stays within one step of the encoded length while a
/// tiny frame is not rounded up to a full step.
const MJPEG_OUTPUT_GROWTH_BYTES: usize = 1024 * 1024;

impl Write for CappedVec<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let needed = self.bytes.len().saturating_add(buf.len());
        if needed > self.cap {
            return Err(std::io::Error::other(format!(
                "MJPEG frame exceeds the {}-byte cap",
                self.cap
            )));
        }
        if needed > self.bytes.capacity() {
            let capacity = self.bytes.capacity();
            let grown = capacity
                .saturating_mul(2)
                .min(capacity.saturating_add(MJPEG_OUTPUT_GROWTH_BYTES));
            let target = grown.max(needed).min(self.cap);
            let additional = target.saturating_sub(self.bytes.len());
            self.bytes
                .try_reserve_exact(additional)
                .map_err(|_| std::io::Error::other("MJPEG output allocation failed"))?;
        }
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Per-frame CPU codec state. Moved into a worker whenever the pool affords
/// more than one slot. Contexts stay inline: boxing would add a per-frame
/// indirection and an allocation that the memory cap already accounts for.
#[allow(
    clippy::large_enum_variant,
    reason = "inline codec contexts avoid per-frame indirection"
)]
enum SerialCodec {
    #[cfg(feature = "video-cpu-h264-enc")]
    H264Bitrate { encoder: H264Encoder },
    #[cfg(feature = "video-cpu-av1-enc")]
    Av1 {
        ctx: rav1e::Context<u8>,
        width: usize,
        height: usize,
    },
    #[cfg(feature = "video-cpu-vp9-enc")]
    Vp9 { encoder: Vp9Encoder },
    Mjpeg {
        quality: u8,
        width: usize,
        height: usize,
        width16: u16,
        height16: u16,
        rgb: Vec<u8>,
    },
}

impl SerialCodec {
    #[allow(
        clippy::too_many_lines,
        reason = "per-codec frame admission and plane copy share one dispatch to keep the borrow scoped"
    )]
    fn encode(&mut self, frame: &Yuv420Frame, path: &Path) -> Result<Units, PipelineError> {
        match self {
            #[cfg(feature = "video-cpu-h264-enc")]
            Self::H264Bitrate { encoder } => {
                let geometry = FrameGeometry::new(path, frame.width, frame.height)?;
                geometry.reject_plane_sizes(path, &frame.as_ref())?;
                let w = usize::try_from(geometry.width)
                    .map_err(|_| encode_error(path, "H.264 width exceeds usize"))?;
                let h = usize::try_from(geometry.height)
                    .map_err(|_| encode_error(path, "H.264 height exceeds usize"))?;
                let planes = H264YuvPlanes::tight(w, h, &frame.y, &frame.u, &frame.v)
                    .ok_or_else(|| encode_error(path, "invalid H.264 source frame geometry"))?;
                // Bitrate mode disables lookahead, scene cut and mb-tree, so
                // one call returns exactly one bounded Annex-B access unit.
                let bytes = encoder
                    .encode_planes(&planes)
                    .map_err(|err| encode_error(path, format!("H.264 encode failed: {err}")))?;
                Ok(h264_access_units(&bytes))
            }
            #[cfg(feature = "video-cpu-av1-enc")]
            Self::Av1 { ctx, width, height } => {
                let w = *width;
                let h = *height;
                let cw = w.div_ceil(2);
                let ch = h.div_ceil(2);
                let mut av1_frame = ctx.new_frame();
                let [y_plane, u_plane, v_plane] = &mut av1_frame.planes;
                for (plane, source, pw, ph) in [
                    (y_plane, frame.y.as_slice(), w, h),
                    (u_plane, frame.u.as_slice(), cw, ch),
                    (v_plane, frame.v.as_slice(), cw, ch),
                ] {
                    for (row, out) in plane.rows_iter_mut().take(ph).enumerate() {
                        let start = row.saturating_mul(pw);
                        let src = source
                            .get(start..start.saturating_add(pw))
                            .ok_or_else(|| encode_error(path, "AV1 source plane is too small"))?;
                        let dest = out
                            .get_mut(..pw)
                            .ok_or_else(|| encode_error(path, "AV1 encoder plane is too small"))?;
                        dest.copy_from_slice(src);
                    }
                }
                ctx.send_frame(av1_frame)
                    .map_err(|err| encode_error(path, format!("AV1 send failed: {err:?}")))?;
                drain_av1(ctx, path)
            }
            #[cfg(feature = "video-cpu-vp9-enc")]
            Self::Vp9 { encoder } => {
                let w = usize::try_from(frame.width)
                    .map_err(|_| encode_error(path, "VP9 width exceeds usize"))?;
                let h = usize::try_from(frame.height)
                    .map_err(|_| encode_error(path, "VP9 height exceeds usize"))?;
                let cw = w.div_ceil(2);
                let ch = h.div_ceil(2);
                if frame.y.len() < w.saturating_mul(h)
                    || frame.u.len() < cw.saturating_mul(ch)
                    || frame.v.len() < cw.saturating_mul(ch)
                {
                    return Err(encode_error(path, "VP9 source plane is too small"));
                }
                encoder
                    .push_frame(
                        [frame.y.as_slice(), frame.u.as_slice(), frame.v.as_slice()],
                        [w, cw, cw],
                        frame.width,
                        frame.height,
                    )
                    .map_err(|err| encode_error(path, format!("VP9 push failed: {err}")))?;
                drain_vp9(encoder, path)
            }
            Self::Mjpeg {
                quality,
                width,
                height,
                width16,
                height16,
                rgb,
            } => {
                let w = *width;
                let h = *height;
                let rgb_len = rgb.len();
                if frame.y.len() < w.saturating_mul(h)
                    || frame.u.len() < (w / 2).saturating_mul(h / 2)
                    || frame.v.len() < (w / 2).saturating_mul(h / 2)
                {
                    return Err(encode_error(path, "MJPEG source plane is too small"));
                }
                let image = fc_yuv::YuvPlanarImage {
                    y_plane: frame.y.as_slice(),
                    y_stride: u32::try_from(w)
                        .map_err(|_| encode_error(path, "MJPEG luma stride exceeds u32"))?,
                    u_plane: frame.u.as_slice(),
                    u_stride: u32::try_from(w / 2)
                        .map_err(|_| encode_error(path, "MJPEG chroma stride exceeds u32"))?,
                    v_plane: frame.v.as_slice(),
                    v_stride: u32::try_from(w / 2)
                        .map_err(|_| encode_error(path, "MJPEG chroma stride exceeds u32"))?,
                    width: frame.width,
                    height: frame.height,
                };
                rgb.fill(0_u8);
                let (range, matrix) = mjpeg_color(path, frame.color)?;
                fc_yuv::yuv420_to_rgb(
                    &image,
                    &mut rgb[..rgb_len],
                    u32::try_from(w.saturating_mul(3))
                        .map_err(|_| encode_error(path, "MJPEG RGB stride exceeds u32"))?,
                    range,
                    matrix,
                )
                .map_err(|err| {
                    encode_error(path, format!("MJPEG YUV→RGB conversion failed: {err}"))
                })?;
                let mut jpeg = Vec::new();
                let mut encoder = fc_jpeg_enc::Encoder::new(
                    CappedVec {
                        bytes: &mut jpeg,
                        cap: MJPEG_PACKET_CAP,
                    },
                    *quality,
                );
                encoder.set_sampling_factor(fc_jpeg_enc::SamplingFactor::F_2_2);
                encoder
                    .encode(
                        &rgb[..rgb_len],
                        *width16,
                        *height16,
                        fc_jpeg_enc::ColorType::Rgb,
                    )
                    .map_err(|err| encode_error(path, format!("MJPEG encode failed: {err}")))?;
                if jpeg.len() > MJPEG_PACKET_CAP {
                    return Err(encode_error(
                        path,
                        format!(
                            "MJPEG frame encoded to {} bytes, above the {MJPEG_PACKET_CAP}-byte cap",
                            jpeg.len()
                        ),
                    ));
                }

                Ok(vec![(jpeg, true)])
            }
        }
    }

    #[cfg_attr(
        not(any(feature = "video-cpu-av1-enc", feature = "video-cpu-vp9-enc")),
        allow(
            unused_variables,
            reason = "path is used only by the gated codec flushers"
        )
    )]
    #[cfg_attr(
        not(any(feature = "video-cpu-av1-enc", feature = "video-cpu-vp9-enc")),
        allow(
            clippy::unnecessary_wraps,
            reason = "the shared Result signature is required by the gated codec flushers"
        )
    )]
    fn flush(&mut self, path: &Path) -> Result<Units, PipelineError> {
        match self {
            #[cfg(feature = "video-cpu-h264-enc")]
            Self::H264Bitrate { encoder } => Ok(h264_access_units(&encoder.flush())),
            #[cfg(feature = "video-cpu-av1-enc")]
            Self::Av1 { ctx, .. } => {
                ctx.flush();
                drain_av1(ctx, path)
            }
            #[cfg(feature = "video-cpu-vp9-enc")]
            Self::Vp9 { encoder } => {
                encoder.flush();
                drain_vp9(encoder, path)
            }
            Self::Mjpeg { .. } => Ok(Vec::new()),
        }
    }
}

#[cfg(feature = "video-cpu-av1-enc")]
fn drain_av1(ctx: &mut rav1e::Context<u8>, path: &Path) -> Result<Units, PipelineError> {
    let mut units = Vec::new();
    loop {
        match ctx.receive_packet() {
            Ok(packet) => units.push((packet.data, packet.frame_type == FrameType::KEY)),
            Err(rav1e::EncoderStatus::Encoded) => {}
            Err(rav1e::EncoderStatus::NeedMoreData | rav1e::EncoderStatus::LimitReached) => break,
            Err(err) => return Err(encode_error(path, format!("AV1 receive failed: {err:?}"))),
        }
    }
    Ok(units)
}

#[cfg(feature = "video-cpu-vp9-enc")]
fn drain_vp9(encoder: &mut Vp9Encoder, path: &Path) -> Result<Units, PipelineError> {
    let mut units = Vec::new();
    loop {
        match encoder.next_packet() {
            Ok(packet) => units.push((packet.data, packet.keyframe)),
            Err(Vp9Error::Again | Vp9Error::Eof) => break,
            Err(err) => {
                return Err(encode_error(
                    path,
                    format!("VP9 packet drain failed: {err}"),
                ));
            }
        }
    }
    Ok(units)
}

fn encode_message(
    codec: &mut Option<SerialCodec>,
    message: &EncodeMessage,
    path: &Path,
) -> EncoderOutput {
    let timing = message.timing;
    let Some(frame) = message.frame.frame() else {
        return Err(encode_error(
            path,
            "streaming frame pool returned an empty frame",
        ));
    };
    let result = match codec {
        Some(codec) => codec.encode(frame, path),
        None => Err(encode_error(path, "streaming encoder was aborted")),
    };
    result.map(|units| (timing, units))
}

/// Serial backend: one optional background worker plus a recycled ring.
struct SerialState {
    pool: Yuv420FramePool,
    codec: Option<SerialCodec>,
    job_tx: Option<mpsc::Sender<EncodeMessage>>,
    result_rx: mpsc::Receiver<EncoderOutput>,
    worker: Option<thread::JoinHandle<()>>,
    abort: AbortFlag,
    pending: VecDeque<EncoderOutput>,
    path: PathBuf,
}

impl SerialState {
    fn push(
        &mut self,
        src: Yuv420FrameRef<'_>,
        geometry: FrameGeometry,
    ) -> Result<(), PipelineError> {
        let mut frame = self.pool.acquire()?;
        if let Some(destination) = frame.frame_mut() {
            fill_frame(destination, src, geometry, &self.path)?;
        }
        let message = EncodeMessage {
            frame,
            timing: FrameTiming {
                pts_us: src.pts_us,
                duration_us: src.duration_us.max(1),
            },
        };
        if self.worker.is_none() {
            let result = encode_message(&mut self.codec, &message, &self.path);
            self.pending.push_back(result);
        } else {
            let tx = self
                .job_tx
                .as_ref()
                .ok_or_else(|| encode_error(&self.path, "streaming encode channel closed"))?;
            tx.send(message)
                .map_err(|_| PipelineError::WorkerPanicked)?;
        }
        Ok(())
    }

    fn join(&mut self) -> Result<(), PipelineError> {
        self.job_tx.take();
        if let Some(handle) = self.worker.take() {
            match handle.join() {
                Ok(()) => {}
                Err(_) => return Err(PipelineError::WorkerPanicked),
            }
        }
        if let Some(codec) = self.codec.as_mut() {
            let units = codec.flush(&self.path)?;
            self.pending.push_back(Ok((
                FrameTiming {
                    pts_us: 0,
                    duration_us: 0,
                },
                units,
            )));
        }
        Ok(())
    }

    fn abort(&mut self) {
        self.abort.set();
        self.pool.abort();
        self.job_tx.take();
        if let Some(handle) = self.worker.take() {
            drop(handle.join());
        }
        self.codec.take();
        self.pending.clear();
    }

    fn peak_pool_bytes(&self) -> u64 {
        self.pool.peak_allocated_bytes()
    }

    fn peak_pool_frames(&self) -> usize {
        self.pool.peak_allocated_frames()
    }
}

fn serial_worker(
    path: &Path,
    codec: SerialCodec,
    flag: &AbortFlag,
    rx: &mpsc::Receiver<EncodeMessage>,
    tx: &mpsc::Sender<EncoderOutput>,
) {
    let mut guard = AbortGuard::new((*flag).clone());
    let mut codec = Some(codec);
    while let Ok(message) = rx.recv() {
        if flag.is_set() {
            break;
        }
        let output = encode_message(&mut codec, &message, path);
        // `message` (and its pooled frame) dies here, immediately recycling
        // the buffer for the producer's next frame.
        drop(message);
        if tx.send(output).is_err() {
            break;
        }
    }
    if !flag.is_set()
        && let Some(codec) = codec.as_mut()
    {
        match codec.flush(path) {
            Ok(units) => {
                drop(tx.send(Ok((
                    FrameTiming {
                        pts_us: 0,
                        duration_us: 0,
                    },
                    units,
                ))));
            }
            Err(err) => {
                drop(tx.send(Err(err)));
            }
        }
    }
    guard.armed = false;
}

/// One GOP job: a private receiver of frames and the worker that owns it.
#[cfg(feature = "video-cpu-h264-enc")]
struct GopJob {
    gop_index: usize,
    frames: mpsc::Receiver<EncodeMessage>,
}

#[cfg(feature = "video-cpu-h264-enc")]
struct H264ParallelState {
    pool: Yuv420FramePool,
    job_tx: Option<mpsc::Sender<GopJob>>,
    result_rx: mpsc::Receiver<GopOutput>,
    workers: Vec<thread::JoinHandle<()>>,
    abort: AbortFlag,
    gop_len: usize,
    current_tx: Option<mpsc::Sender<EncodeMessage>>,
    current_frames: usize,
    next_job: usize,
    next_assemble: usize,
    units: BTreeMap<usize, Units>,
    timings: BTreeMap<usize, Vec<FrameTiming>>,
    path: PathBuf,
}

#[cfg(feature = "video-cpu-h264-enc")]
impl H264ParallelState {
    fn push(
        &mut self,
        src: Yuv420FrameRef<'_>,
        geometry: FrameGeometry,
    ) -> Result<(), PipelineError> {
        if self.current_tx.is_none() || self.current_frames >= self.gop_len {
            self.current_tx.take();
            let (tx, rx) = mpsc::channel::<EncodeMessage>();
            let job = GopJob {
                gop_index: self.next_job,
                frames: rx,
            };
            self.next_job = self.next_job.saturating_add(1);
            let jobs = self
                .job_tx
                .as_ref()
                .ok_or_else(|| encode_error(&self.path, "H.264 GOP workers are gone"))?;
            if jobs.send(job).is_err() {
                return Err(self.send_failure());
            }
            self.current_tx = Some(tx);
            self.current_frames = 0;
        }
        let mut pooled = self.pool.acquire()?;
        if let Some(frame) = pooled.frame_mut() {
            fill_frame(frame, src, geometry, &self.path)?;
        }
        let message = EncodeMessage {
            frame: pooled,
            timing: FrameTiming {
                pts_us: src.pts_us,
                duration_us: src.duration_us.max(1),
            },
        };
        let tx = self
            .current_tx
            .as_ref()
            .ok_or_else(|| encode_error(&self.path, "H.264 GOP channel closed"))?;
        if tx.send(message).is_err() {
            return Err(self.send_failure());
        }
        self.current_frames = self.current_frames.saturating_add(1);
        Ok(())
    }

    fn drain(&mut self) -> Result<Vec<(FrameTiming, Units)>, PipelineError> {
        let mut first_error = None;
        while let Ok(result) = self.result_rx.try_recv() {
            match result {
                Ok((gop, units, timings)) => {
                    self.units.insert(gop, units);
                    self.timings.insert(gop, timings);
                }
                Err(err) => {
                    if first_error.is_none() {
                        first_error = Some(err);
                    }
                    break;
                }
            }
        }
        let mut ready = Vec::new();
        while self.units.contains_key(&self.next_assemble)
            && self.timings.contains_key(&self.next_assemble)
        {
            let units = self.units.remove(&self.next_assemble).unwrap_or_default();
            let timings = self.timings.remove(&self.next_assemble).unwrap_or_default();
            if units.len() != timings.len() {
                return Err(encode_error(
                    &self.path,
                    format!(
                        "H.264 GOP {} produced {} access units for {} frames",
                        self.next_assemble,
                        units.len(),
                        timings.len()
                    ),
                ));
            }
            for (timing, (data, keyframe)) in timings.into_iter().zip(units) {
                ready.push((timing, vec![(data, keyframe)]));
            }
            self.next_assemble = self.next_assemble.saturating_add(1);
        }
        match first_error {
            Some(err) => Err(err),
            None => Ok(ready),
        }
    }

    /// Surfaces a worker's real codec error on a failed channel send. A failing
    /// worker drops its frame/GOP receiver before posting the error, so join
    /// first and only then inspect the result channel; `WorkerPanicked` is the
    /// fallback only when no worker reported an error.
    fn send_failure(&mut self) -> PipelineError {
        let _ = self.join();
        let mut first = None;
        while let Ok(result) = self.result_rx.try_recv() {
            if let Err(err) = result {
                first = Some(err);
                break;
            }
        }
        first.unwrap_or(PipelineError::WorkerPanicked)
    }

    fn join(&mut self) -> Result<(), PipelineError> {
        self.current_tx.take();
        self.job_tx.take();
        let mut first_error = None;
        for handle in self.workers.drain(..) {
            match handle.join() {
                Ok(()) => {}
                Err(_) => {
                    if first_error.is_none() {
                        first_error = Some(PipelineError::WorkerPanicked);
                    }
                }
            }
        }
        match first_error {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    fn abort(&mut self) {
        self.abort.set();
        self.pool.abort();
        self.current_tx.take();
        self.job_tx.take();
        for handle in self.workers.drain(..) {
            drop(handle.join());
        }
        self.units.clear();
        self.timings.clear();
    }

    fn peak_pool_bytes(&self) -> u64 {
        self.pool.peak_allocated_bytes()
    }

    fn peak_pool_frames(&self) -> usize {
        self.pool.peak_allocated_frames()
    }
}

#[cfg(feature = "video-cpu-h264-enc")]
fn h264_gop_worker(
    path: &Path,
    config: &H264EncoderConfig,
    flag: &AbortFlag,
    jobs: &Arc<Mutex<mpsc::Receiver<GopJob>>>,
    results: &mpsc::Sender<GopOutput>,
    output_budget: u64,
) {
    let mut guard = AbortGuard::new((*flag).clone());
    loop {
        let received = jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .recv();
        let Ok(job) = received else { break };
        if flag.is_set() {
            break;
        }
        let result = (|| -> GopOutput {
            let mut encoder = H264Encoder::new((*config).clone())
                .map_err(|err| encode_error(path, format!("{err}")))?;
            let mut units: Units = Vec::new();
            let mut timings = Vec::new();
            let mut count = 0_usize;
            let mut output_bytes = 0_u128;
            // Split each access unit as it is produced and drop the encoded
            // slice immediately. Holding a full GOP of Annex-B bytes and
            // then owning the split units doubled the live scratch while
            // the admission check only reserved one output headroom.
            let mut keep_units = |encoded: &[u8]| -> Result<(), PipelineError> {
                for (data, keyframe) in h264_access_units(encoded) {
                    output_bytes = output_bytes.saturating_add(wide(data.len()));
                    if output_bytes > u128::from(output_budget) {
                        return Err(budget_error(path, output_bytes, output_budget));
                    }
                    units.push((data, keyframe));
                }
                Ok(())
            };
            for message in job.frames {
                if flag.is_set() {
                    return Err(encode_error(path, "H.264 GOP worker was aborted"));
                }
                let Some(frame) = message.frame.frame() else {
                    return Err(encode_error(
                        path,
                        "streaming frame pool returned an empty frame",
                    ));
                };
                let geometry = FrameGeometry::new(path, frame.width, frame.height)?;
                geometry.reject_plane_sizes(path, &frame.as_ref())?;
                let w = usize::try_from(geometry.width)
                    .map_err(|_| encode_error(path, "H.264 width exceeds usize"))?;
                let h = usize::try_from(geometry.height)
                    .map_err(|_| encode_error(path, "H.264 height exceeds usize"))?;
                let planes = H264YuvPlanes::tight(w, h, &frame.y, &frame.u, &frame.v)
                    .ok_or_else(|| encode_error(path, "invalid H.264 source frame geometry"))?;
                let access_unit_bytes = encoder
                    .encode_planes(&planes)
                    .map_err(|err| encode_error(path, format!("H.264 encode failed: {err}")))?;
                keep_units(&access_unit_bytes)?;
                drop(access_unit_bytes);
                timings.push(message.timing);
                count = count.saturating_add(1);
                // The pooled frame is dropped at the end of this iteration.
            }
            keep_units(&encoder.flush())?;
            if units.len() != count {
                return Err(encode_error(
                    path,
                    format!(
                        "H.264 GOP {} produced {} access units for {} frames",
                        job.gop_index,
                        units.len(),
                        count
                    ),
                ));
            }
            if !units.first().is_some_and(|(_, keyframe)| *keyframe) {
                return Err(encode_error(
                    path,
                    format!(
                        "H.264 GOP {} did not start with an IDR keyframe",
                        job.gop_index
                    ),
                ));
            }
            Ok((job.gop_index, units, timings))
        })();
        if results.send(result).is_err() {
            break;
        }
    }
    guard.armed = false;
}

/// Holds all per-backend state behind one enum so `Drop` can abort and join
/// every live worker regardless of the failure point. The serial variant owns
/// the codec context inline; boxing would cost an allocation per track.
#[allow(
    clippy::large_enum_variant,
    reason = "inline serial state avoids a per-track heap indirection"
)]
enum Backend {
    Uninitialized,
    Serial(SerialState),
    #[cfg(feature = "video-cpu-h264-enc")]
    H264Parallel(H264ParallelState),
    Failed(String),
}

impl Backend {
    fn pool_peak_bytes(&self) -> u64 {
        match self {
            Self::Serial(state) => state.peak_pool_bytes(),
            #[cfg(feature = "video-cpu-h264-enc")]
            Self::H264Parallel(state) => state.peak_pool_bytes(),
            Self::Uninitialized | Self::Failed(_) => 0,
        }
    }

    fn pool_peak_frames(&self) -> usize {
        match self {
            Self::Serial(state) => state.peak_pool_frames(),
            #[cfg(feature = "video-cpu-h264-enc")]
            Self::H264Parallel(state) => state.peak_pool_frames(),
            Self::Uninitialized | Self::Failed(_) => 0,
        }
    }

    /// Admitted pool ceiling for the live backend.
    fn max_pool_slots(&self) -> usize {
        match self {
            Self::Serial(state) => state.pool.max_slots(),
            #[cfg(feature = "video-cpu-h264-enc")]
            Self::H264Parallel(state) => state.pool.max_slots(),
            Self::Uninitialized | Self::Failed(_) => 0,
        }
    }

    /// Joins workers on the successful path without setting the abort flag.
    fn join(&mut self, path: &Path) -> Result<(), PipelineError> {
        match self {
            Self::Serial(state) => state.join(),
            #[cfg(feature = "video-cpu-h264-enc")]
            Self::H264Parallel(state) => state.join(),
            Self::Uninitialized => Ok(()),
            Self::Failed(reason) => Err(encode_error(path, reason.clone())),
        }
    }

    /// Aborts on error/drop and joins every worker so no thread leaks.
    fn abort(&mut self) {
        match self {
            Self::Serial(state) => state.abort(),
            #[cfg(feature = "video-cpu-h264-enc")]
            Self::H264Parallel(state) => state.abort(),
            Self::Uninitialized | Self::Failed(_) => {}
        }
    }
}

/// Streaming CPU video encoder. Raw frames are never retained for the whole
/// clip: the only pixel buffers live in a bounded recycled pool.
pub(crate) struct CpuVideoStreamEncoder {
    path: PathBuf,
    mode: VideoEncodeMode,
    track_index: usize,
    fps_num: u32,
    fps_den: u32,
    external_working_bytes: u64,
    memory_cap_bytes: u64,
    /// Optional caller-supplied worker ceiling (mobile/performance-core budgets).
    worker_cap: Option<usize>,
    /// Codec working set plus pool frames admitted at initialization, so a
    /// larger decoded geometry can be re-checked against the same cap later.
    admitted_internal_bytes: u64,
    geometry: Option<FrameGeometry>,
    backend: Backend,
    assembler: Option<StreamPacketAssembler>,
    /// One compact timing per pushed frame. Codecs such as rav1e may defer a
    /// packet until `flush`; the queue pairs those late units with the original
    /// frames instead of dropping them.
    pending_timings: VecDeque<FrameTiming>,
    /// Last timing consumed for a serial backend, reused when a codec emits
    /// more access units than frames were pushed (late flush units).
    last_timing: Option<FrameTiming>,
}

impl CpuVideoStreamEncoder {
    /// Creates an encoder with an explicit per-track byte cap.
    pub(crate) fn new(
        path: &Path,
        mode: VideoEncodeMode,
        track_index: usize,
        fps_num: u32,
        fps_den: u32,
        external_working_bytes: u64,
        memory_cap_bytes: u64,
    ) -> Self {
        Self {
            path: path.to_path_buf(),
            mode,
            track_index,
            fps_num,
            fps_den,
            external_working_bytes,
            memory_cap_bytes,
            worker_cap: None,
            admitted_internal_bytes: 0,
            geometry: None,
            backend: Backend::Uninitialized,
            assembler: None,
            pending_timings: VecDeque::new(),
            last_timing: None,
        }
    }

    /// Caps every internal worker pool to the caller's resource budget.
    pub(crate) fn with_worker_cap(mut self, worker_cap: usize) -> Self {
        self.worker_cap = Some(worker_cap.max(1));
        self
    }

    /// Creates an encoder with the standard 256 MiB cap.
    pub(crate) fn with_default_memory_cap(
        path: &Path,
        mode: VideoEncodeMode,
        track_index: usize,
        fps_num: u32,
        fps_den: u32,
        external_working_bytes: u64,
    ) -> Self {
        Self::new(
            path,
            mode,
            track_index,
            fps_num,
            fps_den,
            external_working_bytes,
            STREAMING_VIDEO_MEMORY_CAP_BYTES,
        )
    }

    /// Derives `(numerator, denominator)` from packet durations, matching the
    /// historical non-temporal CPU encode path.
    pub(crate) fn fps_from_packets(packets: &[ContainerPacket]) -> (u32, u32) {
        // Some demuxers emit 1-tick tail durations for AV1 access units while
        // the nominal frame interval is intact. Sub-millisecond values are
        // therefore not frame durations and must not drive the encoder's time
        // base (rav1e panics on the resulting impossible tile geometry).
        let mut durations: Vec<u64> = packets
            .iter()
            .filter(|packet| packet.duration >= 1_000)
            .map(|packet| packet.duration)
            .collect();
        durations.sort_unstable();
        let duration = if durations.is_empty() {
            1_000_000 / 30
        } else {
            let mid = durations.len() / 2;
            if durations.len().is_multiple_of(2) {
                durations[mid.saturating_sub(1)].saturating_add(durations[mid]) / 2
            } else {
                durations[mid]
            }
        };
        (
            US_TIMESCALE,
            u32::try_from(duration.max(1)).unwrap_or(US_TIMESCALE / 30),
        )
    }

    /// Peak raw frame bytes held by the recycled pool.
    pub(crate) fn peak_pool_bytes(&self) -> u64 {
        self.backend.pool_peak_bytes()
    }

    /// Peak number of raw frames held by the recycled pool.
    pub(crate) fn peak_pool_frames(&self) -> usize {
        self.backend.pool_peak_frames()
    }

    /// Rejects a non-streaming mode before any backend is initialized.
    fn validate_mode(&self) -> Result<(), PipelineError> {
        match self.mode {
            VideoEncodeMode::CpuH264 { .. }
            | VideoEncodeMode::CpuAv1 { .. }
            | VideoEncodeMode::CpuVp9 { .. }
            | VideoEncodeMode::CpuMjpeg { .. } => Ok(()),
            VideoEncodeMode::CpuGif { .. }
            | VideoEncodeMode::CpuWebp { .. }
            | VideoEncodeMode::CpuApng { .. }
            | VideoEncodeMode::CpuJxl { .. }
            | VideoEncodeMode::CpuAvif { .. }
            | VideoEncodeMode::CpuHeic { .. } => Err(encode_error(
                &self.path,
                "animation frames must be encoded by the animation path, not the frame encoder",
            )),
            VideoEncodeMode::NvencH264 { .. } | VideoEncodeMode::NvencHevc { .. } => {
                Err(encode_error(
                    &self.path,
                    "NVENC modes must be encoded on the NVENC backend",
                ))
            }
            VideoEncodeMode::MediaCodecH264 { .. }
            | VideoEncodeMode::MediaCodecHevc { .. }
            | VideoEncodeMode::MediaCodecAv1 { .. } => Err(PipelineError::BackendNotImplemented(
                fastconv_domain::HardwareBackend::Gpu(fastconv_domain::GpuBackend::MediaCodec),
            )),
        }
    }

    fn fail(&mut self, error: PipelineError) -> PipelineError {
        self.backend.abort();
        let reason = error.to_string();
        self.backend = Backend::Failed(reason);
        error
    }

    /// Enqueues one borrowed frame. The first call validates geometry and
    /// admits the whole working set before any buffer is allocated.
    pub(crate) fn push_frame(&mut self, frame: Yuv420FrameRef<'_>) -> Result<(), PipelineError> {
        if let Backend::Failed(reason) = &self.backend {
            return Err(encode_error(&self.path, reason.clone()));
        }
        let geometry = if let Some(geometry) = self.geometry {
            if !geometry.same_dimensions(frame.width, frame.height) {
                return Err(self.fail(encode_error(
                    &self.path,
                    "video frame dimensions change mid-stream",
                )));
            }
            geometry
        } else {
            if let Err(err) = self.validate_mode() {
                return Err(self.fail(err));
            }
            let geometry = match FrameGeometry::new(&self.path, frame.width, frame.height) {
                Ok(geometry) => geometry,
                Err(err) => return Err(self.fail(err)),
            };
            if let Err(err) = self.initialize(geometry) {
                return Err(self.fail(err));
            }
            self.geometry = Some(geometry);
            geometry
        };
        if let Err(err) = geometry.reject_plane_sizes(&self.path, &frame) {
            return Err(self.fail(err));
        }
        let pushed = match &mut self.backend {
            Backend::Serial(state) => state.push(frame, geometry),
            #[cfg(feature = "video-cpu-h264-enc")]
            Backend::H264Parallel(state) => state.push(frame, geometry),
            Backend::Uninitialized | Backend::Failed(_) => Err(encode_error(
                &self.path,
                "streaming encoder backend is not initialized",
            )),
        };
        match pushed {
            Ok(()) => {
                if matches!(self.backend, Backend::Serial(_)) {
                    self.pending_timings.push_back(FrameTiming {
                        pts_us: frame.pts_us,
                        duration_us: frame.duration_us.max(1),
                    });
                }
                self.drain_ready()
            }
            Err(err) => Err(self.fail(err)),
        }
    }

    /// Largest external working set the admitted backend can still accept.
    /// Passed to the decoder so it rejects an oversized coded geometry before
    /// its own scratch buffers grow.
    pub(crate) fn source_working_limit(&self) -> u64 {
        self.memory_cap_bytes
            .saturating_sub(self.admitted_internal_bytes)
    }

    /// Raises the external charge when a decoded frame turns out larger than
    /// the track metadata used at admission. The codec and pool bytes were
    /// already admitted and stay fixed; the combined live set is re-checked
    /// before the frame is pushed. Never lowers the charge.
    pub(crate) fn charge_external_bytes(&mut self, bytes: u64) -> Result<(), PipelineError> {
        if bytes <= self.external_working_bytes {
            return Ok(());
        }
        let live = u128::from(bytes).saturating_add(u128::from(self.admitted_internal_bytes));
        if live > u128::from(self.memory_cap_bytes) {
            return Err(budget_error(&self.path, live, self.memory_cap_bytes));
        }
        self.external_working_bytes = bytes;
        Ok(())
    }

    /// Admits `external + working + slots * frame_bytes <= cap` and returns the
    /// number of affordable pool slots (clamped to 1..=8).
    fn admit_slots(
        &self,
        geometry: FrameGeometry,
        working_bytes: u64,
        path: &Path,
    ) -> Result<usize, PipelineError> {
        let cap = u128::from(self.memory_cap_bytes);
        let external = u128::from(self.external_working_bytes);
        let working = u128::from(working_bytes);
        let one_frame = u128::from(geometry.frame_bytes);
        let needed = external.saturating_add(working).saturating_add(one_frame);
        if needed > cap {
            return Err(budget_error(path, needed, self.memory_cap_bytes));
        }
        let affordable = cap
            .saturating_sub(external)
            .saturating_sub(working)
            .checked_div(one_frame)
            .unwrap_or(0);
        let worker_limit = self.worker_cap.unwrap_or(8);
        Ok(usize::try_from(affordable)
            .unwrap_or(usize::MAX)
            .clamp(1, worker_limit))
    }

    #[allow(
        clippy::too_many_lines,
        reason = "codec configs and their byte budgets must be admitted together before any allocation"
    )]
    fn initialize(&mut self, geometry: FrameGeometry) -> Result<(), PipelineError> {
        match self.mode {
            #[cfg(feature = "video-cpu-h264-enc")]
            VideoEncodeMode::CpuH264 { rate_control } => {
                let w = usize::try_from(geometry.width)
                    .map_err(|_| encode_error(&self.path, "H.264 width overflow"))?;
                let h = usize::try_from(geometry.height)
                    .map_err(|_| encode_error(&self.path, "H.264 height overflow"))?;
                // Bitrate mode drives QP from bitrate/framerate and its rate
                // controller spans the whole clip, so it must stay serial.
                let (qp, bitrate, parallel_gops) = match rate_control {
                    VideoRateControl::Quality(quality) => {
                        (super::quality_to_h264_qp(quality), 0_u32, true)
                    }
                    VideoRateControl::Bitrate(bitrate) => (
                        super::quality_to_h264_qp(VideoQuality::DEFAULT),
                        bitrate.bps(),
                        false,
                    ),
                };
                let mut config = H264EncoderConfig::new(w, h);
                config.qp = qp;
                config.preset = H264Preset::Fast;
                let fps_rounded = self.fps_num.div_ceil(self.fps_den.max(1));
                let gop_size = fps_rounded.clamp(15, 60);
                config.gop_size = gop_size;
                #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
                let framerate = (f64::from(self.fps_num) / f64::from(self.fps_den.max(1))) as f32;
                config.framerate = framerate;
                config.bitrate = bitrate;
                config.lookahead = 0;
                config.scenecut = 0;
                config.mbtree = false;
                if parallel_gops {
                    self.init_h264_parallel(geometry, &config, gop_size)?;
                } else {
                    let working = u64::try_from(config.memory_estimate().total)
                        .unwrap_or(u64::MAX)
                        .saturating_add(H264_WORKER_OUTPUT_HEADROOM_BYTES);
                    // Admit the slot budget before allocating the encoder: a
                    // rejected cap must never leave a codec context behind.
                    let slots = self.admit_slots(geometry, working, &self.path)?;
                    self.init_serial_with_slots(
                        geometry,
                        SerialCodec::H264Bitrate {
                            encoder: H264Encoder::new(config)
                                .map_err(|err| encode_error(&self.path, format!("{err}")))?,
                        },
                        working,
                        slots,
                    )?;
                }
            }
            #[cfg(feature = "video-cpu-av1-enc")]
            VideoEncodeMode::CpuAv1 { rate_control } => {
                let w = usize::try_from(geometry.width)
                    .map_err(|_| encode_error(&self.path, "AV1 width overflow"))?;
                let h = usize::try_from(geometry.height)
                    .map_err(|_| encode_error(&self.path, "AV1 height overflow"))?;
                let (quantizer, bitrate) = match rate_control {
                    VideoRateControl::Quality(quality) => {
                        (super::quality_to_av1_quantizer(quality), 0)
                    }
                    VideoRateControl::Bitrate(bitrate) => (
                        super::quality_to_av1_quantizer(VideoQuality::DEFAULT),
                        i32::try_from(bitrate.bps())
                            .map_err(|_| encode_error(&self.path, "AV1 bitrate exceeds i32"))?,
                    ),
                };
                let mut encoder_config = EncoderConfig::with_speed_preset(8);
                encoder_config.width = w;
                encoder_config.height = h;
                encoder_config.bit_depth = 8;
                encoder_config.chroma_sampling = rav1e::color::ChromaSampling::Cs420;
                encoder_config.time_base =
                    Rational::new(u64::from(self.fps_den), u64::from(self.fps_num));
                encoder_config.quantizer = quantizer;
                encoder_config.bitrate = bitrate;
                encoder_config.min_key_frame_interval = 12;
                encoder_config.max_key_frame_interval = 120;
                encoder_config.speed_settings = SpeedSettings::from_preset(8);
                encoder_config.low_latency = true;
                let thread_cap = self.worker_cap.unwrap_or(4);
                let mut threads = thread::available_parallelism()
                    .unwrap_or(NonZeroUsize::MIN)
                    .get()
                    .clamp(1, thread_cap);
                // rav1e retains up to eight reconstructed frames in each of two
                // reference-frame sets (the second for lookahead), and its
                // frames carry a padded border. Charge both sets at padded size
                // plus per-thread tile scratch: five tight frames undercounted
                // the live set, and the pool counters cannot see codec-owned
                // frames in `finish()`.
                let padded_w = u64::from(geometry.width).saturating_add(64);
                let padded_h = u64::from(geometry.height).saturating_add(64);
                let padded_frame_bytes =
                    padded_w.saturating_mul(padded_h).saturating_mul(3) / 2_u64;
                let (slots, working) = loop {
                    let retained_frames =
                        16_u64.saturating_add(u64::try_from(threads).unwrap_or(0));
                    let working = padded_frame_bytes
                        .saturating_mul(retained_frames)
                        .saturating_add(CODEC_WORKING_HEADROOM_BYTES);
                    match self.admit_slots(geometry, working, &self.path) {
                        Ok(slots) => break (slots, working),
                        Err(_) if threads > 1 => threads -= 1,
                        Err(err) => return Err(err),
                    }
                };
                let ctx = Config::new()
                    .with_encoder_config(encoder_config)
                    .with_threads(threads)
                    .new_context::<u8>()
                    .map_err(|err| {
                        encode_error(&self.path, format!("AV1 encoder init failed: {err}"))
                    })?;
                self.init_serial_with_slots(
                    geometry,
                    SerialCodec::Av1 {
                        ctx,
                        width: w,
                        height: h,
                    },
                    working,
                    slots,
                )?;
            }
            #[cfg(feature = "video-cpu-vp9-enc")]
            VideoEncodeMode::CpuVp9 { rate_control } => {
                let fps = f64::from(self.fps_num) / f64::from(self.fps_den.max(1));
                let (qindex, bitrate_bps) = match rate_control {
                    VideoRateControl::Quality(quality) => {
                        (super::quality_to_vp9_qindex(quality), None)
                    }
                    VideoRateControl::Bitrate(bitrate) => (
                        super::quality_to_vp9_qindex(VideoQuality::DEFAULT),
                        Some(f64::from(bitrate.bps())),
                    ),
                };
                let config = Vp9EncoderConfig {
                    qindex: Some(qindex),
                    bitrate_bps,
                    fps: Some(fps),
                    speed: Some(6),
                    keyframe_interval: Some(60),
                    lag: Some(0),
                    chain: Some(true),
                    ..Vp9EncoderConfig::default()
                };
                // Charge fc-vp9's actual encoder workspace (padded u16
                // source/reconstruction planes, writer reserves, contexts,
                // packed output) instead of a fixed allowance; the tight
                // four-frame term remains as a floor for small frames.
                let working = vp9_streaming_working_bytes(
                    geometry.width,
                    geometry.height,
                    geometry.frame_bytes,
                );
                // Admit before the encoder is constructed so a tight cap fails
                // without leaving an unjoined codec context.
                let slots = self.admit_slots(geometry, working, &self.path)?;
                let mut encoder = Vp9Encoder::default();
                encoder.configure(&config).map_err(|err| {
                    encode_error(&self.path, format!("VP9 encoder config failed: {err}"))
                })?;
                self.init_serial_with_slots(
                    geometry,
                    SerialCodec::Vp9 { encoder },
                    working,
                    slots,
                )?;
            }
            #[cfg(not(feature = "video-cpu-h264-enc"))]
            VideoEncodeMode::CpuH264 { .. } => {
                return Err(disabled_video_encode(&self.path, &self.mode));
            }
            #[cfg(not(feature = "video-cpu-av1-enc"))]
            VideoEncodeMode::CpuAv1 { .. } => {
                return Err(disabled_video_encode(&self.path, &self.mode));
            }
            #[cfg(not(feature = "video-cpu-vp9-enc"))]
            VideoEncodeMode::CpuVp9 { .. } => {
                return Err(disabled_video_encode(&self.path, &self.mode));
            }
            VideoEncodeMode::CpuMjpeg { quality } => {
                let w = usize::try_from(geometry.width)
                    .map_err(|_| encode_error(&self.path, "MJPEG width overflow"))?;
                let h = usize::try_from(geometry.height)
                    .map_err(|_| encode_error(&self.path, "MJPEG height overflow"))?;
                let width16 = u16::try_from(geometry.width)
                    .map_err(|_| encode_error(&self.path, "MJPEG width exceeds 65535"))?;
                let height16 = u16::try_from(geometry.height)
                    .map_err(|_| encode_error(&self.path, "MJPEG height exceeds 65535"))?;
                if geometry.width > MJPEG_MAX_DIMENSION || geometry.height > MJPEG_MAX_DIMENSION {
                    return Err(encode_error(
                        &self.path,
                        format!(
                            "MJPEG dimensions {}x{} exceed the {MJPEG_MAX_DIMENSION}-pixel per-axis cap",
                            geometry.width, geometry.height
                        ),
                    ));
                }
                let pixels = u64::from(geometry.width).saturating_mul(u64::from(geometry.height));
                if pixels > MJPEG_MAX_PIXELS {
                    return Err(encode_error(
                        &self.path,
                        format!(
                            "MJPEG frame of {pixels} pixels exceeds the {MJPEG_MAX_PIXELS}-pixel cap"
                        ),
                    ));
                }
                let rgb_len = w
                    .checked_mul(h)
                    .and_then(|count| count.checked_mul(3))
                    .ok_or_else(|| encode_error(&self.path, "MJPEG RGB buffer length overflow"))?;
                // Peak encoder workspace beyond the RGB scratch: three
                // full-resolution planes, plus the quarter-size chroma output
                // while the full chroma plane it replaces is still alive
                // during subsampling = 3.25 bytes per pixel.
                let encoder_planes = u64::from(geometry.width)
                    .saturating_mul(u64::from(geometry.height))
                    .saturating_mul(13)
                    / 4;
                let working = u64::try_from(rgb_len)
                    .unwrap_or(u64::MAX)
                    .saturating_add(u64::try_from(MJPEG_PACKET_CAP).unwrap_or(u64::MAX))
                    .saturating_add(geometry.frame_bytes)
                    .saturating_add(encoder_planes);
                // Admit the RGB scratch before reserving it: a rejected cap
                // must never allocate a full-size MJPEG plane.
                let slots = self.admit_slots(geometry, working, &self.path)?;
                let mut rgb = Vec::new();
                rgb.try_reserve_exact(rgb_len)
                    .map_err(|_| encode_error(&self.path, "cannot reserve MJPEG RGB buffer"))?;
                rgb.resize(rgb_len, 0_u8);
                let quality_byte = quality.get().max(1);
                self.init_serial_with_slots(
                    geometry,
                    SerialCodec::Mjpeg {
                        quality: quality_byte,
                        width: w,
                        height: h,
                        width16,
                        height16,
                        rgb,
                    },
                    working,
                    slots,
                )?;
            }
            VideoEncodeMode::CpuGif { .. }
            | VideoEncodeMode::CpuWebp { .. }
            | VideoEncodeMode::CpuApng { .. }
            | VideoEncodeMode::CpuJxl { .. }
            | VideoEncodeMode::CpuAvif { .. }
            | VideoEncodeMode::CpuHeic { .. }
            | VideoEncodeMode::NvencH264 { .. }
            | VideoEncodeMode::NvencHevc { .. }
            | VideoEncodeMode::MediaCodecH264 { .. }
            | VideoEncodeMode::MediaCodecHevc { .. }
            | VideoEncodeMode::MediaCodecAv1 { .. } => {
                return Err(encode_error(
                    &self.path,
                    "unsupported streaming video encoder mode",
                ));
            }
        }
        self.assembler = Some(StreamPacketAssembler::new(
            &self.path,
            self.track_index,
            self.mode.codec().as_video_codec(),
            geometry.width,
            geometry.height,
            self.fps_num,
            self.fps_den,
        ));
        Ok(())
    }

    fn init_serial_with_slots(
        &mut self,
        geometry: FrameGeometry,
        codec: SerialCodec,
        working_bytes: u64,
        slots: usize,
    ) -> Result<(), PipelineError> {
        let pool = Yuv420FramePool::new(&self.path, geometry, slots)?;
        // Check the exact pool charge this configuration will use.
        let live = u128::from(self.external_working_bytes)
            .saturating_add(u128::from(working_bytes))
            .saturating_add(wide(slots) * u128::from(geometry.frame_bytes));
        if live > u128::from(self.memory_cap_bytes) {
            return Err(budget_error(&self.path, live, self.memory_cap_bytes));
        }
        self.admitted_internal_bytes = u64::try_from(
            u128::from(working_bytes)
                .saturating_add(wide(slots) * u128::from(geometry.frame_bytes)),
        )
        .unwrap_or(u64::MAX);
        if slots == 1 {
            self.backend = Backend::Serial(SerialState {
                pool,
                codec: Some(codec),
                job_tx: None,
                result_rx: mpsc::channel().1,
                worker: None,
                abort: AbortFlag::new(),
                pending: VecDeque::new(),
                path: self.path.clone(),
            });
            return Ok(());
        }
        let flag = AbortFlag::new();
        let (job_tx, job_rx) = mpsc::channel::<EncodeMessage>();
        let (result_tx, result_rx) = mpsc::channel::<EncoderOutput>();
        let worker = thread::Builder::new()
            .name("fastconv-video-encode".to_owned())
            .spawn({
                let path = self.path.clone();
                let flag = flag.clone();
                move || serial_worker(&path, codec, &flag, &job_rx, &result_tx)
            })
            .map_err(PipelineError::WorkerStartFailed)?;
        self.backend = Backend::Serial(SerialState {
            pool,
            codec: None,
            job_tx: Some(job_tx),
            result_rx,
            worker: Some(worker),
            abort: flag,
            pending: VecDeque::new(),
            path: self.path.clone(),
        });
        Ok(())
    }

    #[cfg(feature = "video-cpu-h264-enc")]
    #[allow(
        clippy::too_many_lines,
        reason = "worker admission, spawn cleanup and backend ownership must be admitted together"
    )]
    fn init_h264_parallel(
        &mut self,
        geometry: FrameGeometry,
        config: &H264EncoderConfig,
        gop_size: u32,
    ) -> Result<(), PipelineError> {
        let gop_len = usize::try_from(gop_size).unwrap_or(usize::MAX);
        // `memory_estimate().total` already includes H.264 reference frames,
        // picture planes, MB arrays and coder scratch. Only the compressed GOP
        // output needs extra headroom; adding the generic 32 MiB here inflated
        // each worker to ~54 MiB and starved the recycled frame ring.
        let per_worker = u64::try_from(config.memory_estimate().total)
            .unwrap_or(u64::MAX)
            .saturating_add(H264_WORKER_OUTPUT_HEADROOM_BYTES);
        let worker_cap = self.worker_cap.unwrap_or(8);
        let mut workers = thread::available_parallelism()
            .unwrap_or(NonZeroUsize::MIN)
            .get()
            .clamp(1, worker_cap);
        // At 1080p60 four workers cost ~25 MiB each (~100 MiB total), leaving
        // ~50 recycled frame slots inside the 256 MiB cap — well over a full
        // GOP, so decode overlaps with several concurrent GOP workers. The cap
        // below remains the binding limit.
        let cap_slots = gop_len.saturating_mul(2).max(8);
        let (workers, slots) = loop {
            let worker_bytes = wide(workers) * u128::from(per_worker);
            let external = u128::from(self.external_working_bytes);
            let frame_bytes = u128::from(geometry.frame_bytes);
            let remaining = u128::from(self.memory_cap_bytes)
                .saturating_sub(external)
                .saturating_sub(worker_bytes);
            let affordable = remaining
                .checked_div(frame_bytes)
                .and_then(|value| usize::try_from(value).ok())
                .unwrap_or(0);
            // Too many workers can starve the ring of a full GOP plus its
            // overlap slots on 8-thread 1080p hosts. Drop workers while at
            // least `gop_len + 8` frames fit, never below two when two workers
            // and two frames still fit the cap.
            if workers > 4 && affordable < gop_len.saturating_add(8) {
                let two_fit = wide(2)
                    .saturating_mul(u128::from(per_worker))
                    .saturating_add(wide(2).saturating_mul(frame_bytes))
                    <= u128::from(self.memory_cap_bytes).saturating_sub(external);
                let min_workers = if two_fit { 2 } else { 1 };
                if workers > min_workers {
                    workers -= 1;
                    continue;
                }
            }
            let slots = affordable.min(cap_slots).max(1);
            let live = worker_bytes
                .saturating_add(wide(slots) * frame_bytes)
                .saturating_add(external);
            if live <= u128::from(self.memory_cap_bytes) {
                break (workers, slots);
            }
            if workers == 1 {
                return Err(budget_error(&self.path, live, self.memory_cap_bytes));
            }
            workers -= 1;
        };
        self.admitted_internal_bytes = u64::try_from(
            wide(workers)
                .saturating_mul(u128::from(per_worker))
                .saturating_add(wide(slots).saturating_mul(u128::from(geometry.frame_bytes))),
        )
        .unwrap_or(u64::MAX);
        let pool = Yuv420FramePool::new(&self.path, geometry, slots)?;
        let flag = AbortFlag::new();
        let (job_tx, job_rx) = mpsc::channel::<GopJob>();
        // `mpsc::Receiver` is not cloneable: the shared mutex lets each worker
        // take the next GOP without duplicating queued frames.
        let job_rx = Arc::new(Mutex::new(job_rx));
        let (result_tx, result_rx) = mpsc::channel::<GopOutput>();
        let mut handles = Vec::with_capacity(workers);
        let mut start_error = None;
        for _ in 0..workers {
            let path = self.path.clone();
            let config = (*config).clone();
            let flag = flag.clone();
            let jobs = job_rx.clone();
            let results = result_tx.clone();
            match thread::Builder::new()
                .name("fastconv-h264-gop".to_owned())
                .spawn(move || {
                    h264_gop_worker(
                        &path,
                        &config,
                        &flag,
                        &jobs,
                        &results,
                        H264_WORKER_OUTPUT_HEADROOM_BYTES,
                    );
                }) {
                Ok(handle) => handles.push(handle),
                Err(err) => {
                    start_error = Some(PipelineError::WorkerStartFailed(err));
                    break;
                }
            }
        }
        if let Some(err) = start_error {
            // The backend does not own the handles yet. Signal abort, close the
            // job channel so every started worker can exit, and join them all
            // before returning the original spawn failure.
            flag.set();
            drop(job_tx);
            drop(result_tx);
            for handle in handles {
                drop(handle.join());
            }
            return Err(err);
        }
        drop(result_tx);
        self.backend = Backend::H264Parallel(H264ParallelState {
            pool,
            job_tx: Some(job_tx),
            result_rx,
            workers: handles,
            abort: flag,
            gop_len,
            current_tx: None,
            current_frames: 0,
            next_job: 0,
            next_assemble: 0,
            units: BTreeMap::new(),
            timings: BTreeMap::new(),
            path: self.path.clone(),
        });
        Ok(())
    }

    /// Drains finished units from every backend and appends them to the packet
    /// assembler in strict GOP/display order.
    fn drain_ready(&mut self) -> Result<(), PipelineError> {
        enum Ready {
            /// Serial codecs can defer packets to `flush`, so their units are
            /// paired with pushed frames through the timing queue.
            Serial(Units),
            /// Parallel H.264 GOPs know exactly which frames produced them.
            #[cfg(feature = "video-cpu-h264-enc")]
            Timed(FrameTiming, Units),
        }
        let mut ready: Vec<Ready> = Vec::new();
        let mut first_error = None;
        match &mut self.backend {
            Backend::Serial(state) => {
                while let Ok(result) = state.result_rx.try_recv() {
                    match result {
                        Ok((_, units)) => ready.push(Ready::Serial(units)),
                        Err(err) => {
                            first_error = Some(err);
                            break;
                        }
                    }
                }
                while let Some(result) = state.pending.pop_front() {
                    match result {
                        Ok((_, units)) => ready.push(Ready::Serial(units)),
                        Err(err) => {
                            first_error = Some(err);
                            break;
                        }
                    }
                }
            }
            #[cfg(feature = "video-cpu-h264-enc")]
            Backend::H264Parallel(state) => match state.drain() {
                Ok(items) => ready.extend(
                    items
                        .into_iter()
                        .map(|(timing, units)| Ready::Timed(timing, units)),
                ),
                Err(err) => first_error = Some(err),
            },
            Backend::Uninitialized | Backend::Failed(_) => {}
        }
        if let Some(err) = first_error {
            return Err(self.fail(err));
        }
        let fallback = FrameTiming {
            pts_us: 0,
            duration_us: 1,
        };
        for item in ready {
            let mut assembler_error = None;
            if let Some(assembler) = self.assembler.as_mut() {
                match item {
                    Ready::Serial(units) => {
                        // A codec may emit nothing for a frame (rav1e defers to
                        // flush). An empty result consumes no timing. Otherwise
                        // every access unit gets its own pushed-frame timing;
                        // late flush units reuse the last one, matching the
                        // original in-memory `make_stream` behaviour.
                        for (data, keyframe) in units {
                            let timing = match self.pending_timings.pop_front() {
                                Some(timing) => {
                                    self.last_timing = Some(timing);
                                    timing
                                }
                                None => self.last_timing.unwrap_or(fallback),
                            };
                            if let Err(err) = assembler.push(
                                data,
                                keyframe,
                                timing.pts_us,
                                timing.duration_us.max(1),
                            ) {
                                assembler_error = Some(err);
                                break;
                            }
                        }
                    }
                    #[cfg(feature = "video-cpu-h264-enc")]
                    Ready::Timed(timing, units) => {
                        for (data, keyframe) in units {
                            if let Err(err) = assembler.push(
                                data,
                                keyframe,
                                timing.pts_us,
                                timing.duration_us.max(1),
                            ) {
                                assembler_error = Some(err);
                                break;
                            }
                        }
                    }
                }
            }
            if let Some(err) = assembler_error {
                return Err(self.fail(err));
            }
        }
        Ok(())
    }

    /// Joins all workers, drains remaining output and finalizes the track.
    pub(crate) fn finish(mut self) -> Result<EncodedVideoStream, PipelineError> {
        if let Backend::Failed(reason) = &self.backend {
            return Err(encode_error(&self.path, reason.clone()));
        }
        if let Err(err) = self.backend.join(&self.path) {
            return Err(self.fail(err));
        }
        self.drain_ready()?;
        // The pool is the only place raw pixels live. Re-prove at completion
        // that it never exceeded the admitted ceiling, even under a codec that
        // allocates lazily on a worker thread.
        let peak_bytes = self.peak_pool_bytes();
        let peak_frames = self.peak_pool_frames();
        let max_slots = self.backend.max_pool_slots();
        if peak_bytes > self.memory_cap_bytes || peak_frames > max_slots {
            return Err(self.fail(budget_error(
                &self.path,
                u128::from(peak_bytes),
                self.memory_cap_bytes,
            )));
        }
        let result = match self.assembler.take() {
            Some(assembler) => assembler.finish(),
            None => Err(encode_error(&self.path, "no video frames to encode")),
        };
        match result {
            Ok(stream) => Ok(stream),
            Err(err) => Err(self.fail(err)),
        }
    }
}

impl Drop for CpuVideoStreamEncoder {
    fn drop(&mut self) {
        self.backend.abort();
    }
}

/// Test-only geometry accessor for the pool-recycling invariant proof.
#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
#[cfg(test)]
pub(crate) fn test_geometry(
    path: &Path,
    width: u32,
    height: u32,
) -> Result<FrameGeometry, PipelineError> {
    FrameGeometry::new(path, width, height)
}

/// Native CPU video encode of a complete in-memory frame list. Kept as a thin
/// wrapper so every historical caller exercises the streaming path.
#[cfg(test)]
pub(crate) fn encode_frames_cpu(
    path: &Path,
    frames: &[Yuv420Frame],
    mode: VideoEncodeMode,
    track_index: usize,
    fps_num: u32,
    fps_den: u32,
) -> Result<EncodedVideoStream, PipelineError> {
    let mut encoder = CpuVideoStreamEncoder::with_default_memory_cap(
        path,
        mode,
        track_index,
        fps_num,
        fps_den,
        0,
    );
    for frame in frames {
        encoder.push_frame(frame.as_ref())?;
    }
    encoder.finish()
}

#[cfg(all(test, feature = "video-cpu-vp9-enc"))]
mod vp9_admission_tests {
    use super::{STREAMING_VIDEO_MEMORY_CAP_BYTES, vp9_streaming_working_bytes};

    /// The full admission sum (working set + at least one raw frame slot)
    /// for a 2560x1440 VP9 streaming encode must fit the 256 MiB cap.
    #[test]
    fn vp9_1440p_admission_fits_streaming_cap() {
        let (width, height) = (2560_u32, 1440_u32);
        let frame_bytes = u64::from(width) * u64::from(height) * 3 / 2;
        let working = vp9_streaming_working_bytes(width, height, frame_bytes);
        let needed = working.saturating_add(frame_bytes);
        assert!(
            needed < STREAMING_VIDEO_MEMORY_CAP_BYTES,
            "1440p VP9 admission sum {needed} must fit the streaming cap"
        );
    }
}
