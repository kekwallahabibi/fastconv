//! Native video codec backends: pure-Rust decoding of all four supported
//! video codecs into a uniform 8-bit planar 4:2:0 frame, and CPU encoding of
//! H.264, AV1 and VP9 into canonical container packets.
//!
//! Every illegal state is rejected explicitly; there is no silent fallback
//! between codecs or bit depths.

use std::borrow::Cow;
#[cfg(feature = "video-cpu-h265-dec")]
use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;

#[cfg_attr(
    not(any(
        feature = "video-cpu-h264-enc",
        feature = "video-cpu-vp9-enc",
        feature = "video-cpu-av1-enc"
    )),
    allow(
        unused_imports,
        reason = "quality type is used by gated encoders and shared test helpers"
    )
)]
use fastconv_domain::{VideoCodec, VideoQuality};
#[cfg(test)]
#[allow(
    unused_imports,
    reason = "rate-control helper is used only by feature-gated video tests"
)]
use fastconv_domain::{VideoEncodeMode, VideoRateControl};
#[cfg(feature = "video-cpu-av1-dec")]
use fc_av1_dec::managed::{Decoder as Av1Decoder, PixelLayout, Planes as Av1Planes};
#[cfg(feature = "video-cpu-h264-dec")]
use fc_h264::{Decoder as H264Decoder, YuvFrame as H264YuvFrame};
#[cfg(feature = "video-cpu-h265-dec")]
use fc_h265::dec::{DecodeError as HevcError, Decoder as HevcDecoder, Frame as HevcFrame};
use fc_jpeg_dec::{ColorSpace, DecoderOptions, JpegDecoder};
#[cfg(feature = "video-cpu-vp9-dec")]
use fc_vp9::{DecodedFrame as Vp9DecodedFrame, Error as Vp9Error, Vp9Decoder};
use fc_yuv::{YuvRange as SimdYuvRange, YuvStandardMatrix};

use crate::PipelineError;
#[cfg(test)]
use crate::filter_hook::RationalFps;
#[cfg(feature = "video-cpu-h264-enc")]
use crate::video_bitstream::is_h264_keyframe_annex_b;
use crate::video_bitstream::{
    avcc_to_annex_b, extract_av1c_from_obu, extract_avcc_from_annex_b, extract_hvcc_from_annex_b,
    hvcc_to_annex_b,
};
#[cfg(test)]
#[allow(
    unused_imports,
    reason = "test-only timescale helper is used by feature-gated video tests"
)]
use crate::video_container::US_TIMESCALE;
use crate::video_container::{ContainerPacket, ContainerTrack};

// Streaming CPU encoding lives in its own file but every public item is
// re-exported here so the historical `video_codecs::*` paths stay valid.
#[path = "video_streaming.rs"]
pub(crate) mod video_streaming_enc;

pub(crate) use video_streaming_enc::{
    CpuVideoStreamEncoder, STREAMING_VIDEO_MEMORY_CAP_BYTES, Yuv420FrameRef,
};

/// Uniform decoded video frame: 8-bit planar YUV 4:2:0 with exact timestamps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Yuv420Frame {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) y: Vec<u8>,
    pub(crate) u: Vec<u8>,
    pub(crate) v: Vec<u8>,
    pub(crate) pts_us: i64,
    pub(crate) duration_us: u64,
    /// Signalled colour of the planes; unsignalled means BT.601 limited.
    pub(crate) color: YuvColor,
}

// Colour descriptions are pure domain values: filter layers need them to
// convert a pad colour with the source matrix/range. Re-export here so every
// historical `video_codecs::YuvColor` path stays unchanged.
pub(crate) use fastconv_domain::{YuvColor, YuvMatrix, YuvRange};

/// Geometry, timing and colour metadata for one decoded 8-bit 4:2:0 frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DecodedFrameInfo {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pts_us: i64,
    pub(crate) duration_us: u64,
    pub(crate) color: YuvColor,
}

/// One encoded video track with canonical container packets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EncodedVideoStream {
    pub(crate) track: ContainerTrack,
    pub(crate) packets: Vec<ContainerPacket>,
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

/// A recognised codec that is not compiled in must never look like a corrupt
/// bitstream or silently fall back to another decoder.
fn disabled_video_codec(path: &Path, codec: VideoCodec) -> PipelineError {
    let feature = match codec {
        VideoCodec::H264 => "video-cpu-h264-dec",
        VideoCodec::Hevc => "video-cpu-h265-dec",
        VideoCodec::Av1 => "video-cpu-av1-dec",
        VideoCodec::Vp9 => "video-cpu-vp9-dec",
        VideoCodec::Jxl => "img-jxl",
        VideoCodec::Avif => "img-avif-dec",
        VideoCodec::Heic => "img-heic-dec",
        _ => {
            return decode_error(
                path,
                format!("codec {codec} is not a supported video decoder"),
            );
        }
    };
    PipelineError::feature_disabled(path, "video decoding", feature)
}

/// Decode order: increasing DTS, then PTS as a tie-breaker.
fn decode_order(packets: &[ContainerPacket]) -> Vec<&ContainerPacket> {
    let mut ordered: Vec<&ContainerPacket> = packets.iter().collect();
    ordered.sort_by_key(|packet| (packet.dts, packet.pts));
    ordered
}

#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
fn median_duration(packets: &[ContainerPacket]) -> u64 {
    let mut durations: Vec<u64> = packets
        .iter()
        .filter(|packet| packet.duration > 0)
        .map(|packet| packet.duration)
        .collect();
    durations.sort_unstable();
    if durations.is_empty() {
        return 1_000_000 / 30;
    }
    let mid = durations.len() / 2;
    if durations.len().is_multiple_of(2) {
        let lo = durations[mid.saturating_sub(1)];
        let hi = durations[mid];
        lo.saturating_add(hi) / 2
    } else {
        durations[mid]
    }
}

fn require_even(path: &Path, width: u32, height: u32) -> Result<(), PipelineError> {
    if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(encode_error(
            path,
            format!("4:2:0 video requires even, non-zero dimensions; got {width}x{height}"),
        ));
    }
    Ok(())
}

/// Copies a strided plane into a tightly packed 8-bit plane, narrowing
/// higher bit depths with a plain MSB shift as required by 4:2:0 8-bit output.
// Every plane's geometry is passed explicitly so extraction needs no wrapper type.
#[cfg(all(
    test,
    any(feature = "video-cpu-av1-dec", feature = "video-cpu-h265-dec")
))]
#[allow(clippy::too_many_arguments)]
#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
fn copy_plane_u16(
    src: &[u16],
    stride: usize,
    crop_x: usize,
    crop_y: usize,
    width: usize,
    height: usize,
    bit_depth: u8,
    out: &mut [u8],
    path: &Path,
) -> Result<(), PipelineError> {
    let shift = bit_depth.saturating_sub(8);
    for row in 0..height {
        let src_row = crop_y
            .saturating_add(row)
            .checked_mul(stride)
            .and_then(|start| start.checked_add(crop_x))
            .ok_or_else(|| decode_error(path, "plane row offset overflow"))?;
        let src = src
            .get(src_row..src_row.saturating_add(width))
            .ok_or_else(|| decode_error(path, "decoded plane row out of bounds"))?;
        let dst = out
            .get_mut(row.saturating_mul(width)..row.saturating_mul(width).saturating_add(width))
            .ok_or_else(|| decode_error(path, "output plane row out of bounds"))?;
        for (slot, sample) in dst.iter_mut().zip(src.iter().copied()) {
            let narrowed = sample >> shift;
            *slot = u8::try_from(narrowed).unwrap_or(u8::MAX);
        }
    }
    Ok(())
}

/// Copies a strided byte plane into a tightly packed 8-bit plane.
// Every plane's geometry is passed explicitly so extraction needs no wrapper type.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
#[cfg(all(test, feature = "video-cpu-vp9-dec"))]
fn copy_plane_u8(
    src: &[u8],
    stride: usize,
    crop_x: usize,
    crop_y: usize,
    width: usize,
    height: usize,
    out: &mut [u8],
    path: &Path,
) -> Result<(), PipelineError> {
    for row in 0..height {
        let src_row = crop_y
            .saturating_add(row)
            .checked_mul(stride)
            .and_then(|start| start.checked_add(crop_x))
            .ok_or_else(|| decode_error(path, "plane row offset overflow"))?;
        let src = src
            .get(src_row..src_row.saturating_add(width))
            .ok_or_else(|| decode_error(path, "decoded plane row out of bounds"))?;
        let dst = out
            .get_mut(row.saturating_mul(width)..row.saturating_mul(width).saturating_add(width))
            .ok_or_else(|| decode_error(path, "output plane row out of bounds"))?;
        dst.copy_from_slice(src);
    }
    Ok(())
}

// MJPEG is a sequence of standalone base-line JPEG images. These caps bound
// work done before any pixel buffer is allocated, so a hostile packet cannot
// turn a small AVI chunk into an unbounded allocation.
const MJPEG_PACKET_CAP: usize = 16 * 1024 * 1024;
const MJPEG_MAX_DIMENSION: u32 = 8192;
const MJPEG_MAX_PIXELS: u64 = 16_777_216;

// ISO/IEC 10918-1 Annex K default Huffman tables. AVI MJPEG often omits DHT
// segments entirely, relying on the decoder to supply these four tables.
const DC_LUMA_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const DC_LUMA_VALUES: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const AC_LUMA_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D];
const AC_LUMA_VALUES: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
    0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5,
    0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
    0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA,
];
const DC_CHROMA_BITS: [u8; 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
const DC_CHROMA_VALUES: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const AC_CHROMA_BITS: [u8; 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77];
const AC_CHROMA_VALUES: [u8; 162] = [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33, 0x52, 0xF0,
    0x15, 0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34, 0xE1, 0x25, 0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26,
    0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5,
    0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3,
    0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA,
    0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA,
];

fn dht_segment(class: u8, id: u8, bits: &[u8; 16], values: &[u8]) -> Vec<u8> {
    let body_len = u16::try_from(19_usize.saturating_add(values.len())).unwrap_or(u16::MAX);
    let mut segment = Vec::with_capacity(21_usize.saturating_add(values.len()));
    segment.extend_from_slice(&[0xFF, 0xC4]);
    segment.extend_from_slice(&body_len.to_be_bytes());
    segment.push((class << 4) | (id & 0x0F));
    segment.extend_from_slice(bits);
    segment.extend_from_slice(values);
    segment
}

/// Standard JPEG Huffman tables are immutable and identical for every MJPEG
/// packet that lacks its own DHT; build them once instead of per packet.
static JPEG_HUFFMAN_TABLES: OnceLock<Vec<u8>> = OnceLock::new();

fn standard_jpeg_huffman_tables() -> &'static [u8] {
    JPEG_HUFFMAN_TABLES.get_or_init(|| {
        let mut tables = Vec::with_capacity(1024);
        tables.extend_from_slice(&dht_segment(0, 0, &DC_LUMA_BITS, &DC_LUMA_VALUES));
        tables.extend_from_slice(&dht_segment(1, 0, &AC_LUMA_BITS, &AC_LUMA_VALUES));
        tables.extend_from_slice(&dht_segment(0, 1, &DC_CHROMA_BITS, &DC_CHROMA_VALUES));
        tables.extend_from_slice(&dht_segment(1, 1, &AC_CHROMA_BITS, &AC_CHROMA_VALUES));
        tables
    })
}

/// Returns the packet with standard Huffman tables injected immediately before
/// SOS when it carries no DHT segment at all. Marker lengths are validated so a
/// truncated or malformed header is rejected rather than decoded partially.
fn mjpeg_with_huffman_tables<'a>(
    path: &Path,
    packet: &'a [u8],
) -> Result<Cow<'a, [u8]>, PipelineError> {
    if packet.len() < 4 || packet[..2] != [0xFF, 0xD8] {
        return Err(decode_error(
            path,
            "MJPEG packet does not start with a JPEG SOI marker",
        ));
    }
    let mut idx = 2_usize;
    let mut has_dht = false;
    let mut sos_start = None;
    while idx < packet.len() {
        if packet[idx] != 0xFF {
            return Err(decode_error(
                path,
                "malformed MJPEG marker segment: missing 0xFF marker prefix",
            ));
        }
        let marker_prefix = idx;
        while packet.get(idx) == Some(&0xFF) {
            idx = idx.saturating_add(1);
        }
        let marker = *packet
            .get(idx)
            .ok_or_else(|| decode_error(path, "truncated MJPEG marker"))?;
        idx = idx.saturating_add(1);
        if marker == 0xDA {
            // Inject before the whole marker, including any 0xFF fill bytes.
            sos_start = Some(marker_prefix);
            break;
        }
        if marker == 0xD9 {
            return Err(decode_error(
                path,
                "MJPEG packet has no start-of-scan marker",
            ));
        }
        if marker == 0x00 {
            return Err(decode_error(
                path,
                "unexpected 0xFF 0x00 byte-stuffing before JPEG start-of-scan",
            ));
        }
        // Standalone markers carry no length.
        if marker == 0x01 || (0xD0..=0xD7).contains(&marker) || marker == 0xD8 {
            continue;
        }
        let len_bytes = packet
            .get(idx..idx.saturating_add(2))
            .ok_or_else(|| decode_error(path, "truncated MJPEG marker length"))?;
        let len = usize::from(u16::from_be_bytes([len_bytes[0], len_bytes[1]]));
        if len < 2 {
            return Err(decode_error(
                path,
                "MJPEG marker segment declares an invalid length",
            ));
        }
        let end = idx.checked_add(len).ok_or_else(|| {
            decode_error(path, "MJPEG marker segment length overflows the packet")
        })?;
        if end > packet.len() {
            return Err(decode_error(
                path,
                "MJPEG marker segment extends past the end of the packet",
            ));
        }
        if marker == 0xC4 {
            has_dht = true;
        }
        idx = end;
    }
    let sos_start =
        sos_start.ok_or_else(|| decode_error(path, "MJPEG packet has no start-of-scan marker"))?;
    if has_dht {
        return Ok(Cow::Borrowed(packet));
    }
    let tables = standard_jpeg_huffman_tables();
    let mut complete = Vec::with_capacity(packet.len().saturating_add(tables.len()));
    complete.extend_from_slice(&packet[..sos_start]);
    complete.extend_from_slice(tables);
    complete.extend_from_slice(&packet[sos_start..]);
    Ok(Cow::Owned(complete))
}

/// Decodes one MJPEG packet into a reusable tightly packed RGB8 scratch buffer.
/// Returns the JPEG's natural (possibly odd) dimensions.
fn mjpeg_decode_rgb(
    path: &Path,
    packet: &[u8],
    rgb: &mut Vec<u8>,
) -> Result<(u16, u16), PipelineError> {
    if packet.len() > MJPEG_PACKET_CAP {
        return Err(decode_error(
            path,
            format!(
                "MJPEG packet of {} bytes exceeds the {MJPEG_PACKET_CAP}-byte cap",
                packet.len()
            ),
        ));
    }
    // Require a complete image with an EOI marker before decoding;
    // truncated scans must not be treated as recoverable.
    let mut end = packet.len();
    while end > 0 && packet[end - 1] == 0 {
        end -= 1;
    }
    if end < 2 || packet[end - 2..end] != [0xFF, 0xD9] {
        return Err(decode_error(
            path,
            "MJPEG packet is missing its JPEG EOI marker",
        ));
    }
    let prepared = mjpeg_with_huffman_tables(path, &packet[..end])?;
    let max_dim = usize::try_from(MJPEG_MAX_DIMENSION).unwrap_or(usize::MAX);
    let options = DecoderOptions::default()
        .jpeg_set_out_colorspace(ColorSpace::RGB)
        .set_max_width(max_dim)
        .set_max_height(max_dim);
    let mut decoder = JpegDecoder::new_with_options(prepared.as_ref(), options);
    decoder
        .decode_headers()
        .map_err(|err| decode_error(path, format!("MJPEG header parse failed: {err}")))?;
    let info = decoder
        .info()
        .ok_or_else(|| decode_error(path, "MJPEG packet has no JPEG SOF metadata"))?;
    let width = u32::from(info.width);
    let height = u32::from(info.height);
    if width == 0 || height == 0 || width > MJPEG_MAX_DIMENSION || height > MJPEG_MAX_DIMENSION {
        return Err(decode_error(
            path,
            format!("MJPEG dimensions {width}x{height} are out of range"),
        ));
    }
    let pixels = u64::from(width).saturating_mul(u64::from(height));
    if pixels > MJPEG_MAX_PIXELS {
        return Err(decode_error(
            path,
            format!("MJPEG frame of {pixels} pixels exceeds the {MJPEG_MAX_PIXELS}-pixel cap"),
        ));
    }
    let expected_rgb = usize::from(info.width)
        .checked_mul(usize::from(info.height))
        .and_then(|count| count.checked_mul(3))
        .ok_or_else(|| decode_error(path, "MJPEG decoded buffer size overflows usize"))?;
    let required = decoder
        .output_buffer_size()
        .ok_or_else(|| decode_error(path, "MJPEG decoded buffer size overflows usize"))?;
    if required != expected_rgb {
        return Err(decode_error(
            path,
            format!(
                "MJPEG decoded RGB buffer size {required} does not match expected {expected_rgb}"
            ),
        ));
    }
    rgb.resize(required, 0);
    decoder
        .decode_into(rgb.as_mut_slice())
        .map_err(|err| decode_error(path, format!("MJPEG decode failed: {err}")))?;
    Ok((info.width, info.height))
}

#[cfg(all(test, feature = "video-cpu-h264-dec"))]
fn h264_frame(frame: H264YuvFrame, pts_us: i64, duration_us: u64) -> Yuv420Frame {
    Yuv420Frame {
        width: u32::try_from(frame.width).unwrap_or(u32::MAX),
        height: u32::try_from(frame.height).unwrap_or(u32::MAX),
        y: frame.y,
        u: frame.u,
        v: frame.v,
        pts_us,
        duration_us,
        color: YuvColor::default(),
    }
}

#[cfg(all(test, feature = "video-cpu-h265-dec"))]
fn hevc_frame(
    frame: &HevcFrame,
    pts_us: i64,
    duration_us: u64,
    path: &Path,
) -> Result<Yuv420Frame, PipelineError> {
    let width = frame.width;
    let height = frame.height;
    if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(decode_error(
            path,
            format!("HEVC decoded odd or zero dimensions: {width}x{height}"),
        ));
    }
    let (cw, ch) = (width / 2, height / 2);
    let picture = frame.picture();
    let (crop_x, crop_y) = (picture.crop.0, picture.crop.1);
    if picture.chroma_format_idc != 1 {
        return Err(decode_error(
            path,
            format!(
                "HEVC chroma format {} is not 4:2:0",
                picture.chroma_format_idc
            ),
        ));
    }
    let mut y = vec![0_u8; width.saturating_mul(height)];
    let mut u = vec![0_u8; cw.saturating_mul(ch)];
    let mut v = vec![0_u8; cw.saturating_mul(ch)];
    copy_plane_u16(
        &picture.planes[0].data,
        picture.planes[0].stride,
        crop_x,
        crop_y,
        width,
        height,
        picture.bit_depth_luma,
        &mut y,
        path,
    )?;
    copy_plane_u16(
        &picture.planes[1].data,
        picture.planes[1].stride,
        crop_x / 2,
        crop_y / 2,
        cw,
        ch,
        picture.bit_depth_chroma,
        &mut u,
        path,
    )?;
    copy_plane_u16(
        &picture.planes[2].data,
        picture.planes[2].stride,
        crop_x / 2,
        crop_y / 2,
        cw,
        ch,
        picture.bit_depth_chroma,
        &mut v,
        path,
    )?;
    Ok(Yuv420Frame {
        width: u32::try_from(width).unwrap_or(u32::MAX),
        height: u32::try_from(height).unwrap_or(u32::MAX),
        y,
        u,
        v,
        pts_us,
        duration_us,
        color: YuvColor::default(),
    })
}

/// Maps a picture's presentation timestamp to the source packet that produced
/// it. A reordered picture can surface while a different access unit is being
/// pushed, so the current packet is not necessarily its source.
#[cfg(feature = "video-cpu-h265-dec")]
fn hevc_pts_to_packet(packets: &[ContainerPacket]) -> HashMap<i64, usize> {
    let mut mapping = HashMap::with_capacity(packets.len());
    for (index, packet) in packets.iter().enumerate() {
        mapping.entry(packet.pts).or_insert(index);
    }
    mapping
}

/// Uses the decoded picture's own timestamp when the decoder supplies one,
/// falling back to the access unit being pushed (or the next expected
/// presentation time while flushing) only when the picture has none.
#[cfg(feature = "video-cpu-h265-dec")]
fn hevc_picture_pts(frame: &HevcFrame, fallback: i64) -> i64 {
    frame.pts.unwrap_or(fallback)
}

#[cfg(feature = "video-cpu-h265-dec")]
fn hevc_picture_duration(
    pts: i64,
    packets: &[ContainerPacket],
    mapping: &HashMap<i64, usize>,
    fallback: u64,
) -> u64 {
    mapping
        .get(&pts)
        .and_then(|&index| packets.get(index))
        .map_or(fallback, |packet| packet.duration)
}

#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
#[cfg(all(test, feature = "video-cpu-av1-dec"))]
fn av1_frame(
    frame: &fc_av1_dec::managed::Frame,
    pts_us: i64,
    duration_us: u64,
    path: &Path,
) -> Result<Yuv420Frame, PipelineError> {
    let width = usize::try_from(frame.width()).map_err(|_| decode_error(path, "AV1 width"))?;
    let height = usize::try_from(frame.height()).map_err(|_| decode_error(path, "AV1 height"))?;
    if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(decode_error(
            path,
            format!("AV1 decoded odd or zero dimensions: {width}x{height}"),
        ));
    }
    let layout = frame.pixel_layout();
    if layout != PixelLayout::I420 {
        return Err(decode_error(
            path,
            format!("AV1 chroma layout {layout:?} is not 4:2:0"),
        ));
    }
    let (cw, ch) = (width / 2, height / 2);
    let mut y = vec![0_u8; width.saturating_mul(height)];
    let mut u = vec![0_u8; cw.saturating_mul(ch)];
    let mut v = vec![0_u8; cw.saturating_mul(ch)];
    match frame.planes() {
        Av1Planes::Depth8(planes) => {
            let y_plane = planes.y();
            let u_plane = planes
                .u()
                .ok_or_else(|| decode_error(path, "AV1 frame has no U plane"))?;
            let v_plane = planes
                .v()
                .ok_or_else(|| decode_error(path, "AV1 frame has no V plane"))?;
            for row in 0..height.min(y_plane.height()) {
                let src = y_plane
                    .row(row)
                    .get(..width.min(y_plane.width()))
                    .ok_or_else(|| decode_error(path, "AV1 Y row is too short"))?;
                let dest = y
                    .get_mut(
                        row.saturating_mul(width)
                            ..row.saturating_mul(width).saturating_add(src.len()),
                    )
                    .ok_or_else(|| decode_error(path, "AV1 Y output overflow"))?;
                dest.copy_from_slice(src);
            }
            for (plane, out, pw, ph) in [(&u_plane, &mut u, cw, ch), (&v_plane, &mut v, cw, ch)] {
                for row in 0..ph.min(plane.height()) {
                    let src = plane
                        .row(row)
                        .get(..pw.min(plane.width()))
                        .ok_or_else(|| decode_error(path, "AV1 chroma row is too short"))?;
                    let dest = out
                        .get_mut(
                            row.saturating_mul(pw)
                                ..row.saturating_mul(pw).saturating_add(src.len()),
                        )
                        .ok_or_else(|| decode_error(path, "AV1 chroma output overflow"))?;
                    dest.copy_from_slice(src);
                }
            }
        }
        Av1Planes::Depth16(planes) => {
            let shift = frame.bit_depth().saturating_sub(8);
            let y_plane = planes.y();
            let u_plane = planes
                .u()
                .ok_or_else(|| decode_error(path, "AV1 frame has no U plane"))?;
            let v_plane = planes
                .v()
                .ok_or_else(|| decode_error(path, "AV1 frame has no V plane"))?;
            for (rows, out, pw, ph) in [
                (y_plane.rows().collect::<Vec<_>>(), &mut y, width, height),
                (u_plane.rows().collect::<Vec<_>>(), &mut u, cw, ch),
                (v_plane.rows().collect::<Vec<_>>(), &mut v, cw, ch),
            ] {
                for (row, src) in rows.into_iter().take(ph).enumerate() {
                    for (x, &sample) in src.iter().take(pw).enumerate() {
                        let value = sample >> shift;
                        if let Some(slot) = out.get_mut(row.saturating_mul(pw).saturating_add(x)) {
                            *slot = u8::try_from(value).unwrap_or(u8::MAX);
                        }
                    }
                }
            }
        }
    }
    Ok(Yuv420Frame {
        width: u32::try_from(width).unwrap_or(u32::MAX),
        height: u32::try_from(height).unwrap_or(u32::MAX),
        y,
        u,
        v,
        pts_us,
        duration_us,
        color: YuvColor::default(),
    })
}

#[cfg(all(test, feature = "video-cpu-vp9-dec"))]
fn vp9_plane(
    src: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    bit_depth: u32,
    path: &Path,
) -> Result<Vec<u8>, PipelineError> {
    let mut out = vec![0_u8; width.saturating_mul(height)];
    if bit_depth <= 8 {
        copy_plane_u8(src, stride, 0, 0, width, height, &mut out, path)?;
    } else {
        let shift = bit_depth.saturating_sub(8);
        for row in 0..height {
            for x in 0..width {
                let idx = row
                    .saturating_mul(stride)
                    .saturating_add(x.saturating_mul(2));
                let bytes = src
                    .get(idx..idx.saturating_add(2))
                    .ok_or_else(|| decode_error(path, "VP9 10-bit plane row is too short"))?;
                let value = u16::from_le_bytes([bytes[0], bytes[1]]) >> shift;
                if let Some(slot) = out.get_mut(row.saturating_mul(width).saturating_add(x)) {
                    *slot = u8::try_from(value).unwrap_or(u8::MAX);
                }
            }
        }
    }
    Ok(out)
}

#[cfg(all(test, feature = "video-cpu-vp9-dec"))]
fn vp9_frame(
    frame: &Vp9DecodedFrame,
    duration_us: u64,
    path: &Path,
) -> Result<Yuv420Frame, PipelineError> {
    let width = usize::try_from(frame.width).map_err(|_| decode_error(path, "VP9 width"))?;
    let height = usize::try_from(frame.height).map_err(|_| decode_error(path, "VP9 height"))?;
    if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(decode_error(
            path,
            format!("VP9 decoded odd or zero dimensions: {width}x{height}"),
        ));
    }
    let (cw, ch) = (width / 2, height / 2);
    let planes = &frame.planes;
    let strides = &frame.strides;
    let plane = |index: usize| -> Result<&[u8], PipelineError> {
        planes
            .get(index)
            .map(Vec::as_slice)
            .ok_or_else(|| decode_error(path, "VP9 frame is missing a plane"))
    };
    let stride = |index: usize| -> Result<usize, PipelineError> {
        strides
            .get(index)
            .copied()
            .ok_or_else(|| decode_error(path, "VP9 frame is missing a stride"))
    };
    Ok(Yuv420Frame {
        width: u32::try_from(width).unwrap_or(u32::MAX),
        height: u32::try_from(height).unwrap_or(u32::MAX),
        y: vp9_plane(plane(0)?, stride(0)?, width, height, frame.bit_depth, path)?,
        u: vp9_plane(plane(1)?, stride(1)?, cw, ch, frame.bit_depth, path)?,
        v: vp9_plane(plane(2)?, stride(2)?, cw, ch, frame.bit_depth, path)?,
        pts_us: frame.pts.unwrap_or(0),
        duration_us,
        color: YuvColor::default(),
    })
}

/// Minimum presentation time at or after each decode-order index.
///
/// Used by the H.264 reorder buffer so a buffered frame is emitted only once no
/// later decode-order packet (including open-GOP leading pictures after a
/// sync-marked frame) can precede it in presentation order.
#[cfg(feature = "video-cpu-h264-dec")]
fn suffix_min_pts(ordered: &[&ContainerPacket]) -> Vec<i64> {
    let mut suffix = vec![0_i64; ordered.len()];
    let mut running_min = i64::MAX;
    for (index, packet) in ordered.iter().enumerate().rev() {
        running_min = running_min.min(packet.pts);
        suffix[index] = running_min;
    }
    suffix
}

/// Drains buffered H.264 frames whose presentation time cannot be preceded by
/// any remaining decode-order packet. At the 16-frame DPB cap an unproven
/// order is rejected explicitly instead of emitting a frame a later picture
/// could still precede.
#[cfg(all(test, feature = "video-cpu-h264-dec"))]
fn drain_ready_h264_reorder_vec(
    path: &Path,
    reorder: &mut Vec<Yuv420Frame>,
    future_min_pts: Option<i64>,
    frames: &mut Vec<Yuv420Frame>,
) -> Result<(), PipelineError> {
    while !reorder.is_empty() {
        let earliest = reorder
            .iter()
            .enumerate()
            .min_by_key(|(_, frame)| frame.pts_us)
            .map_or(0, |(index, _)| index);
        let safe_to_emit =
            future_min_pts.is_none_or(|future_min| reorder[earliest].pts_us <= future_min);
        if safe_to_emit {
            frames.push(reorder.remove(earliest));
        } else if reorder.len() > 16 {
            return Err(decode_error(
                path,
                "H.264 reorder buffer exceeded 16 frames before presentation order was provable",
            ));
        } else {
            break;
        }
    }
    Ok(())
}

/// Emits remaining buffered H.264 frames in presentation order at EOF.
#[cfg(all(test, feature = "video-cpu-h264-dec"))]
fn flush_h264_reorder_vec(reorder: &mut Vec<Yuv420Frame>, frames: &mut Vec<Yuv420Frame>) {
    reorder.sort_by_key(|frame| frame.pts_us);
    frames.append(reorder);
}

#[cfg(feature = "video-cpu-h264-dec")]
fn has_b_frame_reordering(ordered: &[&ContainerPacket]) -> bool {
    ordered.windows(2).any(|pair| pair[1].pts < pair[0].pts)
}

/// Decodes one canonical video track into display-ordered 8-bit YUV 4:2:0
/// frames. Every failure is explicit; unsupported codecs are rejected.
// One branch per codec keeps decode-order and timestamp handling explicit.
#[allow(clippy::too_many_lines)]
#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
#[cfg(test)]
pub(crate) fn decode_video_track(
    path: &Path,
    track: &ContainerTrack,
    packets: &[ContainerPacket],
) -> Result<Vec<Yuv420Frame>, PipelineError> {
    let ordered = decode_order(packets);
    let track_color = source_color(track, &ordered);
    let decoded = match track.codec {
        #[cfg(feature = "video-cpu-h264-dec")]
        VideoCodec::H264 => {
            let mut decoder = H264Decoder::new();
            let mut frames = Vec::with_capacity(ordered.len());
            let needs_reorder = has_b_frame_reordering(&ordered);
            let future_mins = if needs_reorder {
                suffix_min_pts(&ordered)
            } else {
                Vec::new()
            };
            let mut reorder: Vec<Yuv420Frame> =
                Vec::with_capacity(if needs_reorder { 16 } else { 0 });
            for (index, packet) in ordered.iter().enumerate() {
                let annex_b = avcc_to_annex_b(&track.config, &packet.data, true)
                    .map_err(|reason| decode_error(path, reason))?;
                let mut completed: Vec<H264YuvFrame> = Vec::new();
                if let Some(frame) = decoder
                    .decode(&annex_b)
                    .map_err(|err| decode_error(path, format!("H.264 decode failed: {err}")))?
                {
                    completed.push(frame);
                }
                while let Some(frame) = decoder
                    .decode(&[])
                    .map_err(|err| decode_error(path, format!("H.264 decode failed: {err}")))?
                {
                    completed.push(frame);
                }
                for frame in completed {
                    let yuv = h264_frame(frame, packet.pts, packet.duration);
                    if needs_reorder {
                        reorder.push(yuv);
                        let future_min = future_mins.get(index + 1).copied();
                        drain_ready_h264_reorder_vec(path, &mut reorder, future_min, &mut frames)?;
                    } else {
                        frames.push(yuv);
                    }
                }
            }
            while let Some(frame) = decoder
                .decode(&[])
                .map_err(|err| decode_error(path, format!("H.264 decode failed: {err}")))?
            {
                let (pts, duration) = ordered.last().map_or((0, 0), |p| (p.pts, p.duration));
                let yuv = h264_frame(frame, pts, duration);
                if needs_reorder {
                    reorder.push(yuv);
                } else {
                    frames.push(yuv);
                }
            }
            if needs_reorder {
                flush_h264_reorder_vec(&mut reorder, &mut frames);
            }
            if decoder.has_unfinished_picture() {
                return Err(decode_error(
                    path,
                    "H.264 decode failed: truncated stream (incomplete final picture)",
                ));
            }
            Ok(frames)
        }
        #[cfg(feature = "video-cpu-h265-dec")]
        VideoCodec::Hevc => {
            let mut decoder = HevcDecoder::new();
            let mut frames = Vec::with_capacity(ordered.len());
            let mapping = hevc_pts_to_packet(packets);
            let fallback_dur = median_duration(packets);
            for packet in ordered {
                let annex_b = hvcc_to_annex_b(&track.config, &packet.data, true)
                    .map_err(|reason| decode_error(path, reason))?;
                decoder
                    .push_annexb(&annex_b, Some(packet.pts))
                    .map_err(|err| decode_error(path, format!("HEVC decode failed: {err}")))?;
                loop {
                    match decoder.next_frame() {
                        Ok(frame) => {
                            let pts = hevc_picture_pts(&frame, packet.pts);
                            let duration =
                                hevc_picture_duration(pts, packets, &mapping, fallback_dur);
                            frames.push(hevc_frame(&frame, pts, duration, path)?);
                        }
                        Err(HevcError::Again | HevcError::Eof) => break,
                        Err(err) => {
                            return Err(decode_error(path, format!("HEVC drain failed: {err}")));
                        }
                    }
                }
            }
            decoder.flush();
            loop {
                match decoder.next_frame() {
                    Ok(frame) => {
                        let fallback_pts = frames.last().map_or(0, |last| {
                            last.pts_us
                                .saturating_add(i64::try_from(last.duration_us).unwrap_or(1))
                        });
                        let pts = hevc_picture_pts(&frame, fallback_pts);
                        let duration = hevc_picture_duration(pts, packets, &mapping, fallback_dur);
                        frames.push(hevc_frame(&frame, pts, duration, path)?);
                    }
                    Err(HevcError::Again | HevcError::Eof) => break,
                    Err(err) => {
                        return Err(decode_error(path, format!("HEVC flush failed: {err}")));
                    }
                }
            }
            Ok(frames)
        }
        #[cfg(feature = "video-cpu-av1-dec")]
        VideoCodec::Av1 => {
            // `Av1Decoder::new()` uses strict decoding: every decode/flush
            // error below is propagated, never concealed.
            let mut decoder =
                Av1Decoder::new().map_err(|err| decode_error(path, format!("{err}")))?;
            let mut frames = Vec::with_capacity(ordered.len());
            for packet in ordered {
                if let Some(frame) = decoder
                    .decode(&packet.data)
                    .map_err(|err| decode_error(path, format!("AV1 decode failed: {err}")))?
                {
                    frames.push(av1_frame(&frame, packet.pts, packet.duration, path)?);
                }
                while let Some(frame) = decoder
                    .get_frame()
                    .map_err(|err| decode_error(path, format!("AV1 drain failed: {err}")))?
                {
                    frames.push(av1_frame(&frame, packet.pts, packet.duration, path)?);
                }
            }
            for frame in decoder
                .flush()
                .map_err(|err| decode_error(path, format!("AV1 flush failed: {err}")))?
            {
                let pts = u64::try_from(frames.len())
                    .unwrap_or(u64::MAX)
                    .saturating_mul(median_duration(packets));
                frames.push(av1_frame(
                    &frame,
                    i64::try_from(pts).unwrap_or(i64::MAX),
                    median_duration(packets),
                    path,
                )?);
            }
            Ok(frames)
        }
        #[cfg(feature = "video-cpu-vp9-dec")]
        VideoCodec::Vp9 => {
            let mut decoder = Vp9Decoder::new();
            let mut frames = Vec::with_capacity(ordered.len());
            for packet in ordered {
                decoder
                    .push(&packet.data, Some(packet.pts))
                    .map_err(|err| decode_error(path, format!("VP9 push failed: {err}")))?;
                loop {
                    match decoder.next_frame() {
                        Ok(frame) => frames.push(vp9_frame(&frame, packet.duration, path)?),
                        Err(Vp9Error::Again | Vp9Error::Eof) => break,
                        Err(err) => {
                            return Err(decode_error(path, format!("VP9 drain failed: {err}")));
                        }
                    }
                }
            }
            decoder.flush();
            loop {
                match decoder.next_frame() {
                    Ok(frame) => frames.push(vp9_frame(&frame, median_duration(packets), path)?),
                    Err(Vp9Error::Again | Vp9Error::Eof) => break,
                    Err(err) => {
                        return Err(decode_error(path, format!("VP9 flush failed: {err}")));
                    }
                }
            }
            Ok(frames)
        }
        VideoCodec::Mjpeg => {
            let mut frames = Vec::with_capacity(ordered.len());
            let mut rgb = Vec::new();
            let mut retained = 0_u64;
            for packet in ordered {
                let (width, height) = mjpeg_decode_rgb(path, &packet.data, &mut rgb)?;
                let frame = crate::video_anim::rgb_to_yuv420(
                    crate::video_anim::AnimFrameInfo {
                        width: u32::from(width),
                        height: u32::from(height),
                        pts_us: packet.pts,
                        duration_us: packet.duration,
                        channels: 3,
                    },
                    rgb.as_slice(),
                )?;
                // JPEG frames carry their own dimensions, which may be larger
                // than the container geometry the caller used for its estimate.
                // Count each frame as it is retained, before the next decode.
                retained = retained
                    .saturating_add(u64::try_from(frame.y.len()).unwrap_or(u64::MAX))
                    .saturating_add(u64::try_from(frame.u.len()).unwrap_or(u64::MAX))
                    .saturating_add(u64::try_from(frame.v.len()).unwrap_or(u64::MAX));
                crate::video_transcode::enforce_decoded_budget(path, retained)?;
                frames.push(frame);
            }
            Ok(frames)
        }
        VideoCodec::Gif => crate::video_anim::decode_gif_frames_yuv420(
            path,
            crate::video_anim::ANIM_DECODED_BUDGET,
        ),
        VideoCodec::Webp => crate::video_anim::decode_webp_frames_yuv420(
            path,
            crate::video_anim::ANIM_DECODED_BUDGET,
        ),
        VideoCodec::Apng => crate::video_anim::decode_apng_frames_yuv420(
            path,
            crate::video_anim::ANIM_DECODED_BUDGET,
        ),
        #[cfg(feature = "img-jxl")]
        VideoCodec::Jxl => crate::video_anim::decode_jxl_frames_yuv420(
            path,
            crate::video_anim::ANIM_DECODED_BUDGET,
        ),
        #[cfg(feature = "img-avif-dec")]
        VideoCodec::Avif => crate::avif_anim::decode_avif_frames_yuv420(
            path,
            crate::video_anim::ANIM_DECODED_BUDGET,
        ),
        #[cfg(feature = "img-heic-dec")]
        VideoCodec::Heic => crate::heic_anim::decode_heic_frames_yuv420(
            path,
            crate::video_anim::ANIM_DECODED_BUDGET,
        ),
        #[cfg(not(feature = "video-cpu-h264-dec"))]
        VideoCodec::H264 => Err(disabled_video_codec(path, VideoCodec::H264)),
        #[cfg(not(feature = "video-cpu-h265-dec"))]
        VideoCodec::Hevc => Err(disabled_video_codec(path, VideoCodec::Hevc)),
        #[cfg(not(feature = "video-cpu-av1-dec"))]
        VideoCodec::Av1 => Err(disabled_video_codec(path, VideoCodec::Av1)),
        #[cfg(not(feature = "video-cpu-vp9-dec"))]
        VideoCodec::Vp9 => Err(disabled_video_codec(path, VideoCodec::Vp9)),
        #[cfg(not(feature = "img-jxl"))]
        VideoCodec::Jxl => Err(disabled_video_codec(path, VideoCodec::Jxl)),
        #[cfg(not(feature = "img-avif-dec"))]
        VideoCodec::Avif => Err(disabled_video_codec(path, VideoCodec::Avif)),
        #[cfg(not(feature = "img-heic-dec"))]
        VideoCodec::Heic => Err(disabled_video_codec(path, VideoCodec::Heic)),
        other => Err(disabled_video_codec(path, other)),
    };
    let mut frames = decoded?;
    // The streaming path applies the signalled track colour to every frame;
    // do the same for the buffered path so RGB-producing encoders agree with
    // it. JPEG-derived frames are already BT.601 limited and carry no signal,
    // so they keep the explicit default.
    for frame in &mut frames {
        if !frame.color.signalled {
            frame.color = track_color;
        }
    }
    Ok(frames)
}

/// Streaming NV12 decode path shared by the CPU animation pipeline and the
/// NVENC backend.
mod streaming {
    use std::ops::ControlFlow;

    #[cfg(feature = "video-cpu-h264-dec")]
    use super::avcc_to_annex_b;
    #[cfg(feature = "video-cpu-h264-dec")]
    use super::has_b_frame_reordering;
    #[cfg(feature = "video-cpu-h265-dec")]
    use super::hvcc_to_annex_b;
    #[cfg(feature = "video-cpu-av1-dec")]
    use super::{Av1Decoder, Av1Planes, PixelLayout};
    #[allow(
        unused_imports,
        reason = "video helpers are used only by feature-gated tests"
    )]
    use super::{
        ContainerPacket, ContainerTrack, DecodedFrameInfo, Path, PipelineError, VideoCodec,
        YuvColor, YuvMatrix, YuvRange, decode_error, decode_order, disabled_video_codec,
        median_duration, mjpeg_decode_rgb, source_color,
    };
    #[cfg(feature = "video-cpu-h264-dec")]
    use super::{H264Decoder, H264YuvFrame};
    #[cfg(feature = "video-cpu-h265-dec")]
    use super::{
        HevcDecoder, HevcError, HevcFrame, hevc_picture_duration, hevc_picture_pts,
        hevc_pts_to_packet,
    };
    #[cfg(feature = "video-cpu-vp9-dec")]
    use super::{Vp9DecodedFrame, Vp9Decoder, Vp9Error};

    type PackFn<'a> = dyn FnMut(&mut [u8], usize) -> Result<(), PipelineError> + 'a;

    /// Estimates the frame rate implied by the median packet duration, rounded
    /// to the nearest integer so 16,666 µs and 16,667 µs both resolve to 60 fps.
    ///
    /// Kept as a pure helper so the streaming GPU path and CPU path share one
    /// definition of "fps" derived from container timing. Only the optional
    /// NVENC backend consumes it in a non-test build.
    #[allow(
        dead_code,
        unused_imports,
        unused_variables,
        reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
    )]
    #[cfg(test)]
    pub(crate) fn estimate_video_fps_from_packets(packets: &[ContainerPacket]) -> u32 {
        let duration = median_duration(packets).max(1);
        let fps = 1_000_000_u64.saturating_add(duration / 2) / duration;
        u32::try_from(fps.clamp(1, 240)).unwrap_or(30)
    }

    /// Byte length of one pitched NV12 frame (Y plane then interleaved UV plane).
    ///
    /// Validates even, non-zero dimensions and that `pitch` can hold a full row.
    pub(crate) fn nv12_buffer_len(
        width: u32,
        height: u32,
        pitch: usize,
    ) -> Result<usize, PipelineError> {
        let path = Path::new("nv12-buffer");
        if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return Err(decode_error(
                path,
                format!("NV12 requires even, non-zero dimensions; got {width}x{height}"),
            ));
        }
        let w = usize::try_from(width).map_err(|_| decode_error(path, "NV12 width overflow"))?;
        let h = usize::try_from(height).map_err(|_| decode_error(path, "NV12 height overflow"))?;
        if pitch < w {
            return Err(decode_error(
                path,
                format!("NV12 pitch {pitch} is smaller than width {w}"),
            ));
        }
        let rows = h
            .checked_add(h / 2)
            .ok_or_else(|| decode_error(path, "NV12 row count overflow"))?;
        pitch
            .checked_mul(rows)
            .ok_or_else(|| decode_error(path, "NV12 buffer length overflow"))
    }

    /// Writes one decoded frame into a caller-owned NV12 buffer.
    ///
    /// Rows are written sequentially into `dst` and padding bytes past `width`
    /// are never touched; the caller zeroes the buffer once at allocation. Every
    /// row writer receives a slice covering exactly `width` bytes.
    #[allow(
        dead_code,
        unused_imports,
        unused_variables,
        reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
    )]
    fn write_nv12<FY, FUV>(
        dst: &mut [u8],
        pitch: usize,
        width: usize,
        height: usize,
        path: &Path,
        write_y: &mut FY,
        write_uv: &mut FUV,
    ) -> Result<(), PipelineError>
    where
        FY: FnMut(&mut [u8], usize) -> Result<(), PipelineError>,
        FUV: FnMut(&mut [u8], usize) -> Result<(), PipelineError>,
    {
        if pitch < width {
            return Err(decode_error(
                path,
                format!("NV12 pitch {pitch} is smaller than width {width}"),
            ));
        }
        let uv_rows = height / 2;
        let plane_rows = height
            .checked_add(uv_rows)
            .ok_or_else(|| decode_error(path, "NV12 row count overflow"))?;
        let required = pitch
            .checked_mul(plane_rows)
            .ok_or_else(|| decode_error(path, "NV12 buffer size overflow"))?;
        if dst.len() < required {
            return Err(decode_error(
                path,
                format!(
                    "NV12 buffer of {} bytes is smaller than required {required}",
                    dst.len()
                ),
            ));
        }
        for row in 0..height {
            let start = row * pitch;
            write_y(&mut dst[start..start + width], row)?;
        }
        let uv_base = height * pitch;
        for row in 0..uv_rows {
            let start = uv_base + row * pitch;
            write_uv(&mut dst[start..start + width], row)?;
        }
        Ok(())
    }

    /// Validates a decoded plane is large enough for the requested crop window.
    #[allow(
        dead_code,
        unused_imports,
        unused_variables,
        reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
    )]
    fn require_plane_dims(
        path: &Path,
        name: &str,
        (need_w, need_h): (usize, usize),
        (got_w, got_h): (usize, usize),
    ) -> Result<(), PipelineError> {
        if got_w < need_w || got_h < need_h {
            return Err(decode_error(
                path,
                format!("AV1 {name} plane {got_w}x{got_h} is smaller than {need_w}x{need_h}"),
            ));
        }
        Ok(())
    }

    /// Packs one decoded frame through the caller's callback. Geometry is checked
    /// once here so every codec's row writer can rely on even, non-zero dimensions.
    #[allow(
        dead_code,
        unused_imports,
        unused_variables,
        reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
    )]
    fn emit_nv12_frame<FY, FUV>(
        path: &Path,
        on_frame: &mut impl FnMut(
            DecodedFrameInfo,
            &mut dyn FnMut(&mut [u8], usize) -> Result<(), PipelineError>,
        ) -> Result<(), PipelineError>,
        info: DecodedFrameInfo,
        mut write_y: FY,
        mut write_uv: FUV,
    ) -> Result<(), PipelineError>
    where
        FY: FnMut(&mut [u8], usize) -> Result<(), PipelineError>,
        FUV: FnMut(&mut [u8], usize) -> Result<(), PipelineError>,
    {
        let w =
            usize::try_from(info.width).map_err(|_| decode_error(path, "frame width overflow"))?;
        let h = usize::try_from(info.height)
            .map_err(|_| decode_error(path, "frame height overflow"))?;
        if w == 0 || h == 0 || !w.is_multiple_of(2) || !h.is_multiple_of(2) {
            return Err(decode_error(
                path,
                format!(
                    "decoded 4:2:0 frame has odd or zero dimensions: {}x{}",
                    info.width, info.height
                ),
            ));
        }
        let mut pack = |dst: &mut [u8], pitch: usize| -> Result<(), PipelineError> {
            write_nv12(dst, pitch, w, h, path, &mut write_y, &mut write_uv)
        };
        on_frame(info, &mut pack)
    }

    #[cfg(feature = "video-cpu-av1-dec")]
    fn emit_av1_depth8<F>(
        path: &Path,
        planes: &fc_av1_dec::managed::Planes8<'_>,
        info: DecodedFrameInfo,
        width: usize,
        height: usize,
        on_frame: &mut F,
    ) -> Result<(), PipelineError>
    where
        F: FnMut(
            DecodedFrameInfo,
            &mut dyn FnMut(&mut [u8], usize) -> Result<(), PipelineError>,
        ) -> Result<(), PipelineError>,
    {
        let y_plane = planes.y();
        let u_plane = planes
            .u()
            .ok_or_else(|| decode_error(path, "AV1 frame has no U plane"))?;
        let v_plane = planes
            .v()
            .ok_or_else(|| decode_error(path, "AV1 frame has no V plane"))?;
        require_plane_dims(
            path,
            "Y",
            (width, height),
            (y_plane.width(), y_plane.height()),
        )?;
        let cw = width / 2;
        require_plane_dims(
            path,
            "U",
            (cw, height / 2),
            (u_plane.width(), u_plane.height()),
        )?;
        require_plane_dims(
            path,
            "V",
            (cw, height / 2),
            (v_plane.width(), v_plane.height()),
        )?;
        let write_y = |dst_row: &mut [u8], row: usize| {
            let src = y_plane
                .row(row)
                .get(..width)
                .ok_or_else(|| decode_error(path, "AV1 Y row is too short"))?;
            dst_row.copy_from_slice(src);
            Ok(())
        };
        let write_uv = |dst_row: &mut [u8], row: usize| {
            let u_src = u_plane
                .row(row)
                .get(..cw)
                .ok_or_else(|| decode_error(path, "AV1 U row is too short"))?;
            let v_src = v_plane
                .row(row)
                .get(..cw)
                .ok_or_else(|| decode_error(path, "AV1 V row is too short"))?;
            for (pair, (&u, &v)) in dst_row
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(u_src.iter().zip(v_src.iter()))
            {
                pair[0] = u;
                pair[1] = v;
            }
            Ok(())
        };
        emit_nv12_frame(path, on_frame, info, write_y, write_uv)
    }

    #[cfg(feature = "video-cpu-av1-dec")]
    fn emit_av1_depth16<F>(
        path: &Path,
        planes: &fc_av1_dec::managed::Planes16<'_>,
        shift: u8,
        info: DecodedFrameInfo,
        width: usize,
        height: usize,
        on_frame: &mut F,
    ) -> Result<(), PipelineError>
    where
        F: FnMut(
            DecodedFrameInfo,
            &mut dyn FnMut(&mut [u8], usize) -> Result<(), PipelineError>,
        ) -> Result<(), PipelineError>,
    {
        let y_plane = planes.y();
        let u_plane = planes
            .u()
            .ok_or_else(|| decode_error(path, "AV1 frame has no U plane"))?;
        let v_plane = planes
            .v()
            .ok_or_else(|| decode_error(path, "AV1 frame has no V plane"))?;
        require_plane_dims(
            path,
            "Y",
            (width, height),
            (y_plane.width(), y_plane.height()),
        )?;
        let cw = width / 2;
        require_plane_dims(
            path,
            "U",
            (cw, height / 2),
            (u_plane.width(), u_plane.height()),
        )?;
        require_plane_dims(
            path,
            "V",
            (cw, height / 2),
            (v_plane.width(), v_plane.height()),
        )?;
        let write_y = |dst_row: &mut [u8], row: usize| {
            let src = y_plane
                .row(row)
                .get(..width)
                .ok_or_else(|| decode_error(path, "AV1 Y row is too short"))?;
            for (slot, &sample) in dst_row.iter_mut().zip(src.iter()) {
                *slot = u8::try_from(sample >> shift).unwrap_or(u8::MAX);
            }
            Ok(())
        };
        let write_uv = |dst_row: &mut [u8], row: usize| {
            let u_src = u_plane
                .row(row)
                .get(..cw)
                .ok_or_else(|| decode_error(path, "AV1 U row is too short"))?;
            let v_src = v_plane
                .row(row)
                .get(..cw)
                .ok_or_else(|| decode_error(path, "AV1 V row is too short"))?;
            for (pair, (&u, &v)) in dst_row
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(u_src.iter().zip(v_src.iter()))
            {
                pair[0] = u8::try_from(u >> shift).unwrap_or(u8::MAX);
                pair[1] = u8::try_from(v >> shift).unwrap_or(u8::MAX);
            }
            Ok(())
        };
        emit_nv12_frame(path, on_frame, info, write_y, write_uv)
    }

    /// Maps the AV1 signal description onto our RGB matrix/range model. The
    /// range is independent of the matrix: an AV1 frame can be full range with
    /// no matrix description at all.
    #[cfg(feature = "video-cpu-av1-dec")]
    pub(super) fn av1_color(
        matrix: fc_av1_dec::managed::MatrixCoefficients,
        range: YuvRange,
    ) -> YuvColor {
        use fc_av1_dec::managed::MatrixCoefficients as Mc;
        match matrix {
            Mc::BT709 => YuvColor::specified(YuvMatrix::Bt709, range),
            Mc::BT2020NCL => YuvColor::specified(YuvMatrix::Bt2020, range),
            Mc::BT470BG | Mc::BT601 | Mc::Unspecified | Mc::Reserved => {
                YuvColor::specified(YuvMatrix::Bt601, range)
            }
            other => YuvColor::specified(YuvMatrix::Unsupported(other as u8), range),
        }
    }

    #[cfg(feature = "video-cpu-av1-dec")]
    fn emit_av1_frame<F>(
        path: &Path,
        frame: &fc_av1_dec::managed::Frame,
        pts_us: i64,
        duration_us: u64,
        on_frame: &mut F,
    ) -> Result<(), PipelineError>
    where
        F: FnMut(
            DecodedFrameInfo,
            &mut dyn FnMut(&mut [u8], usize) -> Result<(), PipelineError>,
        ) -> Result<(), PipelineError>,
    {
        let width = usize::try_from(frame.width()).map_err(|_| decode_error(path, "AV1 width"))?;
        let height =
            usize::try_from(frame.height()).map_err(|_| decode_error(path, "AV1 height"))?;
        if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return Err(decode_error(
                path,
                format!("AV1 decoded odd or zero dimensions: {width}x{height}"),
            ));
        }
        let layout = frame.pixel_layout();
        if layout != PixelLayout::I420 {
            return Err(decode_error(
                path,
                format!("AV1 chroma layout {layout:?} is not 4:2:0"),
            ));
        }
        let infos = frame.color_info();
        let range = match infos.color_range {
            fc_av1_dec::managed::ColorRange::Full => YuvRange::Full,
            fc_av1_dec::managed::ColorRange::Limited => YuvRange::Limited,
        };
        let color = av1_color(infos.matrix_coefficients, range);
        let info = DecodedFrameInfo {
            width: frame.width(),
            height: frame.height(),
            pts_us,
            duration_us,
            color,
        };
        match frame.planes() {
            Av1Planes::Depth8(planes) => {
                emit_av1_depth8(path, &planes, info, width, height, on_frame)
            }
            Av1Planes::Depth16(planes) => emit_av1_depth16(
                path,
                &planes,
                frame.bit_depth().saturating_sub(8),
                info,
                width,
                height,
                on_frame,
            ),
        }
    }

    #[cfg(feature = "video-cpu-h264-dec")]
    fn emit_h264_frame<F>(
        path: &Path,
        frame: &H264YuvFrame,
        pts_us: i64,
        duration_us: u64,
        on_frame: &mut F,
    ) -> Result<(), PipelineError>
    where
        F: FnMut(
            DecodedFrameInfo,
            &mut dyn FnMut(&mut [u8], usize) -> Result<(), PipelineError>,
        ) -> Result<(), PipelineError>,
    {
        let width = frame.width;
        let height = frame.height;
        let cw = width / 2;
        let info = DecodedFrameInfo {
            width: u32::try_from(width).unwrap_or(u32::MAX),
            height: u32::try_from(height).unwrap_or(u32::MAX),
            pts_us,
            duration_us,
            color: YuvColor::default(),
        };
        let write_y = |dst_row: &mut [u8], row: usize| {
            let start = row
                .checked_mul(width)
                .ok_or_else(|| decode_error(path, "H.264 Y row offset overflow"))?;
            let end = start
                .checked_add(width)
                .ok_or_else(|| decode_error(path, "H.264 Y row offset overflow"))?;
            let src = frame
                .y
                .get(start..end)
                .ok_or_else(|| decode_error(path, "H.264 Y row out of bounds"))?;
            dst_row.copy_from_slice(src);
            Ok(())
        };
        let write_uv = |dst_row: &mut [u8], row: usize| {
            let start = row
                .checked_mul(cw)
                .ok_or_else(|| decode_error(path, "H.264 chroma row offset overflow"))?;
            let end = start
                .checked_add(cw)
                .ok_or_else(|| decode_error(path, "H.264 chroma row offset overflow"))?;
            let u_src = frame
                .u
                .get(start..end)
                .ok_or_else(|| decode_error(path, "H.264 U row out of bounds"))?;
            let v_src = frame
                .v
                .get(start..end)
                .ok_or_else(|| decode_error(path, "H.264 V row out of bounds"))?;
            for (pair, (&u, &v)) in dst_row
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(u_src.iter().zip(v_src.iter()))
            {
                pair[0] = u;
                pair[1] = v;
            }
            Ok(())
        };
        emit_nv12_frame(path, on_frame, info, write_y, write_uv)
    }

    #[cfg(feature = "video-cpu-h265-dec")]
    fn emit_hevc_frame<F>(
        path: &Path,
        frame: &HevcFrame,
        pts_us: i64,
        duration_us: u64,
        on_frame: &mut F,
    ) -> Result<(), PipelineError>
    where
        F: FnMut(
            DecodedFrameInfo,
            &mut dyn FnMut(&mut [u8], usize) -> Result<(), PipelineError>,
        ) -> Result<(), PipelineError>,
    {
        let width = frame.width;
        let height = frame.height;
        if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return Err(decode_error(
                path,
                format!("HEVC decoded odd or zero dimensions: {width}x{height}"),
            ));
        }
        let picture = frame.picture();
        let (crop_x, crop_y) = (picture.crop.0, picture.crop.1);
        if picture.chroma_format_idc != 1 {
            return Err(decode_error(
                path,
                format!(
                    "HEVC chroma format {} is not 4:2:0",
                    picture.chroma_format_idc
                ),
            ));
        }
        let cw = width / 2;
        let shift_y = picture.bit_depth_luma.saturating_sub(8);
        let shift_c = picture.bit_depth_chroma.saturating_sub(8);
        let info = DecodedFrameInfo {
            width: u32::try_from(width).unwrap_or(u32::MAX),
            height: u32::try_from(height).unwrap_or(u32::MAX),
            pts_us,
            duration_us,
            color: YuvColor::default(),
        };
        let write_y = |dst_row: &mut [u8], row: usize| {
            let plane = &picture.planes[0];
            let start = row
                .checked_add(crop_y)
                .and_then(|r| r.checked_mul(plane.stride))
                .and_then(|s| s.checked_add(crop_x))
                .ok_or_else(|| decode_error(path, "HEVC Y row offset overflow"))?;
            let end = start
                .checked_add(width)
                .ok_or_else(|| decode_error(path, "HEVC Y row offset overflow"))?;
            let src = plane
                .data
                .get(start..end)
                .ok_or_else(|| decode_error(path, "HEVC Y row out of bounds"))?;
            for (slot, &sample) in dst_row.iter_mut().zip(src.iter()) {
                *slot = u8::try_from(sample >> shift_y).unwrap_or(u8::MAX);
            }
            Ok(())
        };
        let write_uv = |dst_row: &mut [u8], row: usize| {
            let u_plane = &picture.planes[1];
            let v_plane = &picture.planes[2];
            let (cx, cy) = (crop_x / 2, crop_y / 2);
            let u_start = row
                .checked_add(cy)
                .and_then(|r| r.checked_mul(u_plane.stride))
                .and_then(|s| s.checked_add(cx))
                .ok_or_else(|| decode_error(path, "HEVC U row offset overflow"))?;
            let v_start = row
                .checked_add(cy)
                .and_then(|r| r.checked_mul(v_plane.stride))
                .and_then(|s| s.checked_add(cx))
                .ok_or_else(|| decode_error(path, "HEVC V row offset overflow"))?;
            let u_src = u_plane
                .data
                .get(u_start..u_start.saturating_add(cw))
                .ok_or_else(|| decode_error(path, "HEVC U row out of bounds"))?;
            let v_src = v_plane
                .data
                .get(v_start..v_start.saturating_add(cw))
                .ok_or_else(|| decode_error(path, "HEVC V row out of bounds"))?;
            for (pair, (&u, &v)) in dst_row
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(u_src.iter().zip(v_src.iter()))
            {
                pair[0] = u8::try_from(u >> shift_c).unwrap_or(u8::MAX);
                pair[1] = u8::try_from(v >> shift_c).unwrap_or(u8::MAX);
            }
            Ok(())
        };
        emit_nv12_frame(path, on_frame, info, write_y, write_uv)
    }

    #[cfg(feature = "video-cpu-vp9-dec")]
    fn vp9_sample(
        plane: &[u8],
        stride: usize,
        row: usize,
        x: usize,
        bit_depth: u32,
        path: &Path,
    ) -> Result<u8, PipelineError> {
        if bit_depth <= 8 {
            let index = row
                .checked_mul(stride)
                .and_then(|v| v.checked_add(x))
                .ok_or_else(|| decode_error(path, "VP9 sample offset overflow"))?;
            plane
                .get(index)
                .copied()
                .ok_or_else(|| decode_error(path, "VP9 8-bit sample out of bounds"))
        } else {
            let shift = bit_depth.saturating_sub(8);
            let x2 = x
                .checked_mul(2)
                .ok_or_else(|| decode_error(path, "VP9 sample offset overflow"))?;
            let index = row
                .checked_mul(stride)
                .and_then(|v| v.checked_add(x2))
                .ok_or_else(|| decode_error(path, "VP9 sample offset overflow"))?;
            let bytes = plane
                .get(index..index.saturating_add(2))
                .ok_or_else(|| decode_error(path, "VP9 10-bit sample out of bounds"))?;
            Ok(u8::try_from(u16::from_le_bytes([bytes[0], bytes[1]]) >> shift).unwrap_or(u8::MAX))
        }
    }

    #[cfg(feature = "video-cpu-vp9-dec")]
    fn emit_vp9_frame<F>(
        path: &Path,
        frame: &Vp9DecodedFrame,
        duration_us: u64,
        on_frame: &mut F,
    ) -> Result<(), PipelineError>
    where
        F: FnMut(
            DecodedFrameInfo,
            &mut dyn FnMut(&mut [u8], usize) -> Result<(), PipelineError>,
        ) -> Result<(), PipelineError>,
    {
        let width = usize::try_from(frame.width).map_err(|_| decode_error(path, "VP9 width"))?;
        let height = usize::try_from(frame.height).map_err(|_| decode_error(path, "VP9 height"))?;
        if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return Err(decode_error(
                path,
                format!("VP9 decoded odd or zero dimensions: {width}x{height}"),
            ));
        }
        let planes = &frame.planes;
        let strides = &frame.strides;
        let plane = |index: usize| {
            planes
                .get(index)
                .map(Vec::as_slice)
                .ok_or_else(|| decode_error(path, "VP9 frame is missing a plane"))
        };
        let stride = |index: usize| {
            strides
                .get(index)
                .copied()
                .ok_or_else(|| decode_error(path, "VP9 frame is missing a stride"))
        };
        let y_plane = plane(0)?;
        let y_stride = stride(0)?;
        let u_plane = plane(1)?;
        let u_stride = stride(1)?;
        let v_plane = plane(2)?;
        let v_stride = stride(2)?;
        let bit_depth = frame.bit_depth;
        let write_y = |dst_row: &mut [u8], row: usize| {
            for (x, slot) in dst_row.iter_mut().enumerate() {
                *slot = vp9_sample(y_plane, y_stride, row, x, bit_depth, path)?;
            }
            Ok(())
        };
        let write_uv = |dst_row: &mut [u8], row: usize| {
            for (x, pair) in dst_row.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                pair[0] = vp9_sample(u_plane, u_stride, row, x, bit_depth, path)?;
                pair[1] = vp9_sample(v_plane, v_stride, row, x, bit_depth, path)?;
            }
            Ok(())
        };
        let info = DecodedFrameInfo {
            width: u32::try_from(width).unwrap_or(u32::MAX),
            height: u32::try_from(height).unwrap_or(u32::MAX),
            pts_us: frame.pts.unwrap_or(0),
            duration_us,
            color: YuvColor::default(),
        };
        emit_nv12_frame(path, on_frame, info, write_y, write_uv)
    }

    #[cfg(feature = "video-cpu-h264-dec")]
    fn drain_ready_stream_h264_reorder<F>(
        path: &Path,
        reorder: &mut Vec<(H264YuvFrame, i64, u64)>,
        future_min_pts: Option<i64>,
        on_frame: &mut F,
    ) -> Result<(), PipelineError>
    where
        F: FnMut(
            DecodedFrameInfo,
            &mut dyn FnMut(&mut [u8], usize) -> Result<(), PipelineError>,
        ) -> Result<(), PipelineError>,
    {
        while !reorder.is_empty() {
            let earliest = reorder
                .iter()
                .enumerate()
                .min_by_key(|(_, (_, pts, _))| *pts)
                .map_or(0, |(index, _)| index);
            let safe_to_emit =
                future_min_pts.is_none_or(|future_min| reorder[earliest].1 <= future_min);
            if safe_to_emit {
                let (frame, pts, duration) = reorder.remove(earliest);
                emit_h264_frame(path, &frame, pts, duration, on_frame)?;
            } else if reorder.len() > 16 {
                return Err(decode_error(
                    path,
                    "H.264 reorder buffer exceeded 16 frames before presentation order was provable",
                ));
            } else {
                break;
            }
        }
        Ok(())
    }

    #[cfg(feature = "video-cpu-h264-dec")]
    fn flush_stream_h264_reorder<F>(
        path: &Path,
        reorder: &mut Vec<(H264YuvFrame, i64, u64)>,
        on_frame: &mut F,
    ) -> Result<(), PipelineError>
    where
        F: FnMut(
            DecodedFrameInfo,
            &mut dyn FnMut(&mut [u8], usize) -> Result<(), PipelineError>,
        ) -> Result<(), PipelineError>,
    {
        reorder.sort_by_key(|(_, pts, _)| *pts);
        for (frame, pts, duration) in reorder.drain(..) {
            emit_h264_frame(path, &frame, pts, duration, on_frame)?;
        }
        Ok(())
    }

    #[cfg(feature = "video-cpu-h264-dec")]
    fn stream_h264(
        path: &Path,
        track: &ContainerTrack,
        ordered: &[&ContainerPacket],
        on_frame: &mut impl FnMut(
            DecodedFrameInfo,
            &mut dyn FnMut(&mut [u8], usize) -> Result<(), PipelineError>,
        ) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError> {
        let mut decoder = H264Decoder::new();
        // Charge the decoder's peak working set (current picture,
        // filtered clone, MB state, cropped output, retained
        // references) against the streaming byte budget before
        // allocation; the decoder models it from coded geometry.
        decoder.set_memory_budget_bytes(super::STREAMING_VIDEO_MEMORY_CAP_BYTES);
        let needs_reorder = has_b_frame_reordering(ordered);
        let future_mins = if needs_reorder {
            super::suffix_min_pts(ordered)
        } else {
            Vec::new()
        };
        let mut reorder: Vec<(H264YuvFrame, i64, u64)> =
            Vec::with_capacity(if needs_reorder { 16 } else { 0 });
        let mut last_stamp: Option<(i64, u64)> = None;
        for (index, packet) in ordered.iter().enumerate() {
            let annex_b = avcc_to_annex_b(&track.config, &packet.data, true)
                .map_err(|reason| decode_error(path, reason))?;
            // Drain every completed picture from this access unit (the
            // decoder queues any extras for later calls).
            let mut frames: Vec<H264YuvFrame> = Vec::new();
            if let Some(frame) = decoder
                .decode(&annex_b)
                .map_err(|err| decode_error(path, format!("H.264 decode failed: {err}")))?
            {
                frames.push(frame);
            }
            while let Some(frame) = decoder
                .decode(&[])
                .map_err(|err| decode_error(path, format!("H.264 decode failed: {err}")))?
            {
                frames.push(frame);
            }
            last_stamp = Some((packet.pts, packet.duration));
            for frame in frames {
                if needs_reorder {
                    reorder.push((frame, packet.pts, packet.duration));
                    let future_min = future_mins.get(index + 1).copied();
                    drain_ready_stream_h264_reorder(path, &mut reorder, future_min, on_frame)?;
                } else {
                    emit_h264_frame(path, &frame, packet.pts, packet.duration, on_frame)?;
                }
            }
        }
        // End-of-stream drain: queued pictures still belong to the last
        // access unit's timestamp.
        if let Some((pts, duration)) = last_stamp {
            while let Some(frame) = decoder
                .decode(&[])
                .map_err(|err| decode_error(path, format!("H.264 decode failed: {err}")))?
            {
                if needs_reorder {
                    reorder.push((frame, pts, duration));
                } else {
                    emit_h264_frame(path, &frame, pts, duration, on_frame)?;
                }
            }
        }
        if needs_reorder {
            flush_stream_h264_reorder(path, &mut reorder, on_frame)?;
        }
        if decoder.has_unfinished_picture() {
            return Err(decode_error(
                path,
                "H.264 decode failed: truncated stream (incomplete final picture)",
            ));
        }
        Ok(())
    }

    #[cfg(feature = "video-cpu-h265-dec")]
    fn stream_hevc(
        path: &Path,
        track: &ContainerTrack,
        ordered: &[&ContainerPacket],
        packets: &[ContainerPacket],
        on_frame: &mut impl FnMut(
            DecodedFrameInfo,
            &mut dyn FnMut(&mut [u8], usize) -> Result<(), PipelineError>,
        ) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError> {
        let mut decoder = HevcDecoder::new();
        // Cap DPB pictures, tile grids, and slice scratch against the
        // streaming byte budget instead of the decoder's 1 GiB default.
        let budget_bytes =
            usize::try_from(super::STREAMING_VIDEO_MEMORY_CAP_BYTES).unwrap_or(usize::MAX);
        decoder.set_memory_budget_bytes(budget_bytes);
        let mapping = hevc_pts_to_packet(packets);
        let fallback_dur = median_duration(packets);
        let mut last_pts_dur: Option<(i64, u64)> = None;
        for packet in ordered {
            let annex_b = hvcc_to_annex_b(&track.config, &packet.data, true)
                .map_err(|reason| decode_error(path, reason))?;
            decoder
                .push_annexb(&annex_b, Some(packet.pts))
                .map_err(|err| decode_error(path, format!("HEVC decode failed: {err}")))?;
            loop {
                match decoder.next_frame() {
                    Ok(frame) => {
                        let pts = hevc_picture_pts(&frame, packet.pts);
                        let duration = hevc_picture_duration(pts, packets, &mapping, fallback_dur);
                        emit_hevc_frame(path, &frame, pts, duration, on_frame)?;
                        last_pts_dur = Some((pts, duration));
                    }
                    Err(HevcError::Again | HevcError::Eof) => break,
                    Err(err) => {
                        return Err(decode_error(path, format!("HEVC drain failed: {err}")));
                    }
                }
            }
        }
        decoder.flush();
        loop {
            match decoder.next_frame() {
                Ok(frame) => {
                    let fallback_pts = last_pts_dur.map_or(0, |(pts, duration)| {
                        pts.saturating_add(i64::try_from(duration).unwrap_or(1))
                    });
                    let pts = hevc_picture_pts(&frame, fallback_pts);
                    let duration = hevc_picture_duration(pts, packets, &mapping, fallback_dur);
                    emit_hevc_frame(path, &frame, pts, duration, on_frame)?;
                    last_pts_dur = Some((pts, duration));
                }
                Err(HevcError::Again | HevcError::Eof) => break,
                Err(err) => return Err(decode_error(path, format!("HEVC flush failed: {err}"))),
            }
        }
        Ok(())
    }

    #[cfg(feature = "video-cpu-av1-dec")]
    fn stream_av1(
        path: &Path,
        ordered: &[&ContainerPacket],
        packets: &[ContainerPacket],
        on_frame: &mut impl FnMut(
            DecodedFrameInfo,
            &mut dyn FnMut(&mut [u8], usize) -> Result<(), PipelineError>,
        ) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError> {
        let mut decoder = Av1Decoder::new().map_err(|err| decode_error(path, format!("{err}")))?;
        let mut emitted = 0_usize;
        for packet in ordered {
            if let Some(frame) = decoder
                .decode(&packet.data)
                .map_err(|err| decode_error(path, format!("AV1 decode failed: {err}")))?
            {
                emit_av1_frame(path, &frame, packet.pts, packet.duration, on_frame)?;
                emitted = emitted.saturating_add(1);
            }
            while let Some(frame) = decoder
                .get_frame()
                .map_err(|err| decode_error(path, format!("AV1 drain failed: {err}")))?
            {
                emit_av1_frame(path, &frame, packet.pts, packet.duration, on_frame)?;
                emitted = emitted.saturating_add(1);
            }
        }
        let median = median_duration(packets);
        for frame in decoder
            .flush()
            .map_err(|err| decode_error(path, format!("AV1 flush failed: {err}")))?
        {
            let pts = u64::try_from(emitted)
                .unwrap_or(u64::MAX)
                .saturating_mul(median);
            emit_av1_frame(
                path,
                &frame,
                i64::try_from(pts).unwrap_or(i64::MAX),
                median,
                on_frame,
            )?;
            emitted = emitted.saturating_add(1);
        }
        Ok(())
    }

    #[cfg(feature = "video-cpu-vp9-dec")]
    fn stream_vp9(
        path: &Path,
        ordered: &[&ContainerPacket],
        packets: &[ContainerPacket],
        on_frame: &mut impl FnMut(
            DecodedFrameInfo,
            &mut dyn FnMut(&mut [u8], usize) -> Result<(), PipelineError>,
        ) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError> {
        let mut decoder = Vp9Decoder::new();
        for packet in ordered {
            decoder
                .push(&packet.data, Some(packet.pts))
                .map_err(|err| decode_error(path, format!("VP9 push failed: {err}")))?;
            loop {
                match decoder.next_frame() {
                    Ok(frame) => emit_vp9_frame(path, &frame, packet.duration, on_frame)?,
                    Err(Vp9Error::Again | Vp9Error::Eof) => break,
                    Err(err) => return Err(decode_error(path, format!("VP9 drain failed: {err}"))),
                }
            }
        }
        decoder.flush();
        loop {
            match decoder.next_frame() {
                Ok(frame) => emit_vp9_frame(path, &frame, median_duration(packets), on_frame)?,
                Err(Vp9Error::Again | Vp9Error::Eof) => break,
                Err(err) => return Err(decode_error(path, format!("VP9 flush failed: {err}"))),
            }
        }
        Ok(())
    }

    /// MJPEG has no reorder state: decode each JPEG into RGB, then write it
    /// straight into the caller's NV12 buffer. Odd dimensions are padded by
    /// edge replication inside `write_nv12`, so the reported frame geometry is
    /// rounded up to even exactly like every other 4:2:0 decoder here.
    fn stream_mjpeg(
        path: &Path,
        ordered: &[&ContainerPacket],
        on_frame: &mut impl FnMut(
            DecodedFrameInfo,
            &mut dyn FnMut(&mut [u8], usize) -> Result<(), PipelineError>,
        ) -> Result<(), PipelineError>,
    ) -> Result<(), PipelineError> {
        let mut rgb = Vec::new();
        for packet in ordered {
            let (width, height) = mjpeg_decode_rgb(path, &packet.data, &mut rgb)?;
            let width = u32::from(width);
            let height = u32::from(height);
            let even_width = width
                .checked_add(width & 1)
                .ok_or_else(|| decode_error(path, "MJPEG width overflows when padded"))?;
            let even_height = height
                .checked_add(height & 1)
                .ok_or_else(|| decode_error(path, "MJPEG height overflows when padded"))?;
            let info = DecodedFrameInfo {
                width: even_width,
                height: even_height,
                pts_us: packet.pts,
                duration_us: packet.duration,
                // JPEG is decoded to RGB first; the fixed BT.601 conversion in
                // `write_nv12` is the same one used by the animation path.
                color: YuvColor::default(),
            };
            let mut pack = |dst: &mut [u8], pitch: usize| {
                crate::video_anim::write_nv12(&rgb, width, height, dst, pitch)
            };
            on_frame(info, &mut pack)?;
        }
        Ok(())
    }

    /// Decodes one canonical video track and streams each frame straight into a
    /// caller-provided NV12 buffer via `on_frame`. No `Yuv420Frame` is ever built.
    ///
    /// The callback receives frame metadata plus a `pack_nv12` closure with the
    /// signature `FnMut(&mut [u8], usize)`. It supplies the destination buffer and
    /// pitch; the closure writes one NV12 frame directly into it. Returning `Err`
    /// from the callback aborts decoding immediately.
    pub(crate) fn decode_video_track_streaming<F>(
        path: &Path,
        track: &ContainerTrack,
        packets: &[ContainerPacket],
        on_frame: F,
    ) -> Result<(), PipelineError>
    where
        F: FnMut(
            DecodedFrameInfo,
            &mut dyn FnMut(&mut [u8], usize) -> Result<(), PipelineError>,
        ) -> Result<(), PipelineError>,
    {
        decode_video_track_streaming_with_cancel(path, track, packets, on_frame, &|| false)
    }

    /// [`decode_video_track_streaming`] with a cancellation predicate. Backends
    /// that can wait for output without delivering a frame (the Android
    /// `MediaCodec` drain) check it between polls; other decoders only observe
    /// it through the frame callback.
    // One branch per codec keeps decode-order and timestamp handling explicit.
    #[allow(
        clippy::too_many_lines,
        reason = "one explicit decode branch per supported codec"
    )]
    pub(crate) fn decode_video_track_streaming_with_cancel<F>(
        path: &Path,
        track: &ContainerTrack,
        packets: &[ContainerPacket],
        mut on_frame: F,
        cancel: &dyn Fn() -> bool,
    ) -> Result<(), PipelineError>
    where
        F: FnMut(
            DecodedFrameInfo,
            &mut dyn FnMut(&mut [u8], usize) -> Result<(), PipelineError>,
        ) -> Result<(), PipelineError>,
    {
        if cancel() {
            return Err(PipelineError::Cancelled);
        }
        let ordered = decode_order(packets);
        // Derive the source colour description once per track. Frames whose
        // decoder signals its own colour (AV1) keep that; everything else gets
        // the signalled track value, or the explicit BT.601 default only when
        // the bitstream carries no colour description at all.
        let track_color = source_color(track, &ordered);
        let mut deliver =
            |mut info: DecodedFrameInfo, pack: &mut PackFn<'_>| -> Result<(), PipelineError> {
                if !info.color.signalled {
                    info.color = track_color;
                }
                on_frame(info, pack)
            };
        match track.codec {
            #[cfg(feature = "video-cpu-h264-dec")]
            VideoCodec::H264 => stream_h264(path, track, &ordered, &mut deliver),
            #[cfg(all(
                not(feature = "video-cpu-h264-dec"),
                target_os = "android",
                feature = "mediacodec"
            ))]
            VideoCodec::H264 => crate::gpu::mediacodec::decode_video_track_mediacodec_streaming(
                path,
                track,
                &ordered,
                packets,
                &mut deliver,
                cancel,
            ),
            #[cfg(feature = "video-cpu-h265-dec")]
            VideoCodec::Hevc => stream_hevc(path, track, &ordered, packets, &mut deliver),
            #[cfg(all(
                not(feature = "video-cpu-h265-dec"),
                target_os = "android",
                feature = "mediacodec"
            ))]
            VideoCodec::Hevc => crate::gpu::mediacodec::decode_video_track_mediacodec_streaming(
                path,
                track,
                &ordered,
                packets,
                &mut deliver,
                cancel,
            ),
            #[cfg(feature = "video-cpu-av1-dec")]
            VideoCodec::Av1 => stream_av1(path, &ordered, packets, &mut deliver),
            #[cfg(all(
                not(feature = "video-cpu-av1-dec"),
                target_os = "android",
                feature = "mediacodec"
            ))]
            VideoCodec::Av1 => crate::gpu::mediacodec::decode_video_track_mediacodec_streaming(
                path,
                track,
                &ordered,
                packets,
                &mut deliver,
                cancel,
            ),
            #[cfg(feature = "video-cpu-vp9-dec")]
            VideoCodec::Vp9 => stream_vp9(path, &ordered, packets, &mut deliver),
            #[cfg(all(
                not(feature = "video-cpu-vp9-dec"),
                target_os = "android",
                feature = "mediacodec"
            ))]
            VideoCodec::Vp9 => crate::gpu::mediacodec::decode_video_track_mediacodec_streaming(
                path,
                track,
                &ordered,
                packets,
                &mut deliver,
                cancel,
            ),
            VideoCodec::Mjpeg => stream_mjpeg(path, &ordered, &mut deliver),
            VideoCodec::Gif => {
                crate::video_anim::decode_gif_frames_streaming_nv12(path, |info, pack| {
                    deliver(
                        DecodedFrameInfo {
                            width: info.width,
                            height: info.height,
                            pts_us: info.pts_us,
                            duration_us: info.duration_us,
                            color: YuvColor::default(),
                        },
                        pack,
                    )
                })
            }
            VideoCodec::Webp => {
                crate::video_anim::decode_webp_frames_streaming_nv12(path, |info, pack| {
                    deliver(
                        DecodedFrameInfo {
                            width: info.width,
                            height: info.height,
                            pts_us: info.pts_us,
                            duration_us: info.duration_us,
                            color: YuvColor::default(),
                        },
                        pack,
                    )
                })
            }
            VideoCodec::Apng => {
                crate::video_anim::decode_apng_frames_streaming_nv12(path, |info, pack| {
                    deliver(
                        DecodedFrameInfo {
                            width: info.width,
                            height: info.height,
                            pts_us: info.pts_us,
                            duration_us: info.duration_us,
                            color: YuvColor::default(),
                        },
                        pack,
                    )
                })
            }
            #[cfg(feature = "img-jxl")]
            VideoCodec::Jxl => {
                crate::video_anim::decode_jxl_frames_streaming_nv12(path, |info, pack| {
                    deliver(
                        DecodedFrameInfo {
                            width: info.width,
                            height: info.height,
                            pts_us: info.pts_us,
                            duration_us: info.duration_us,
                            color: YuvColor::default(),
                        },
                        pack,
                    )
                })
            }
            #[cfg(feature = "img-avif-dec")]
            VideoCodec::Avif => {
                crate::avif_anim::decode_avif_frames_streaming_nv12(path, |info, pack| {
                    deliver(
                        DecodedFrameInfo {
                            width: info.width,
                            height: info.height,
                            pts_us: info.pts_us,
                            duration_us: info.duration_us,
                            color: YuvColor::default(),
                        },
                        pack,
                    )
                })
            }
            #[cfg(feature = "img-heic-dec")]
            VideoCodec::Heic => {
                crate::heic_anim::decode_heic_frames_streaming_nv12(path, |info, pack| {
                    deliver(
                        DecodedFrameInfo {
                            width: info.width,
                            height: info.height,
                            pts_us: info.pts_us,
                            duration_us: info.duration_us,
                            color: YuvColor::default(),
                        },
                        pack,
                    )
                })
            }
            #[cfg(all(
                not(feature = "video-cpu-h264-dec"),
                not(all(target_os = "android", feature = "mediacodec"))
            ))]
            VideoCodec::H264 => Err(disabled_video_codec(path, VideoCodec::H264)),
            #[cfg(all(
                not(feature = "video-cpu-h265-dec"),
                not(all(target_os = "android", feature = "mediacodec"))
            ))]
            VideoCodec::Hevc => Err(disabled_video_codec(path, VideoCodec::Hevc)),
            #[cfg(all(
                not(feature = "video-cpu-av1-dec"),
                not(all(target_os = "android", feature = "mediacodec"))
            ))]
            VideoCodec::Av1 => Err(disabled_video_codec(path, VideoCodec::Av1)),
            #[cfg(all(
                not(feature = "video-cpu-vp9-dec"),
                not(all(target_os = "android", feature = "mediacodec"))
            ))]
            VideoCodec::Vp9 => Err(disabled_video_codec(path, VideoCodec::Vp9)),
            #[cfg(not(feature = "img-jxl"))]
            VideoCodec::Jxl => Err(disabled_video_codec(path, VideoCodec::Jxl)),
            #[cfg(not(feature = "img-avif-dec"))]
            VideoCodec::Avif => Err(disabled_video_codec(path, VideoCodec::Avif)),
            #[cfg(not(feature = "img-heic-dec"))]
            VideoCodec::Heic => Err(disabled_video_codec(path, VideoCodec::Heic)),
            other => Err(disabled_video_codec(path, other)),
        }
    }

    /// `ControlFlow`-returning variant used by frame extraction. A `Break`
    /// from the callback stops decoding immediately: the existing `Result`-
    /// based plumbing is translated through a private sentinel that can never
    /// escape into a real pipeline error.
    pub(crate) fn decode_video_track_streaming_ctrl<F>(
        path: &Path,
        track: &ContainerTrack,
        packets: &[ContainerPacket],
        mut on_frame: F,
        cancel: &dyn Fn() -> bool,
    ) -> Result<ControlFlow<()>, PipelineError>
    where
        F: FnMut(
            DecodedFrameInfo,
            &mut dyn FnMut(&mut [u8], usize) -> Result<(), PipelineError>,
        ) -> Result<ControlFlow<()>, PipelineError>,
    {
        let mut stopped = false;
        let wrapped =
            |info: DecodedFrameInfo, pack: &mut PackFn<'_>| -> Result<(), PipelineError> {
                match on_frame(info, pack)? {
                    ControlFlow::Continue(()) => Ok(()),
                    ControlFlow::Break(()) => {
                        stopped = true;
                        Err(decode_error(path, crate::video_anim::FRAMES_EARLY_STOP))
                    }
                }
            };
        match decode_video_track_streaming_with_cancel(path, track, packets, wrapped, cancel) {
            Ok(()) => Ok(ControlFlow::Continue(())),
            Err(PipelineError::DecodeFailed { reason, .. })
                if stopped && reason == crate::video_anim::FRAMES_EARLY_STOP =>
            {
                Ok(ControlFlow::Break(()))
            }
            Err(err) => Err(err),
        }
    }
} // mod streaming

/// Reads the source colour description from canonical codec configuration.
/// Unparseable or absent VUI data means "not signalled", never a silent guess.
/// Preserves `full_range` independently of matrix availability. Signalled
/// matrices without an RGB converter (constant luminance 10, SMPTE 240M, ...)
/// are carried as `Unsupported` so only the RGB conversion rejects them.
fn source_color(track: &ContainerTrack, packets: &[&ContainerPacket]) -> YuvColor {
    let resolve = |matrix: Option<u8>, full_range: bool| -> YuvColor {
        let range = if full_range {
            YuvRange::Full
        } else {
            YuvRange::Limited
        };
        let matrix = match matrix {
            Some(1) => YuvMatrix::Bt709,
            Some(9) => YuvMatrix::Bt2020,
            Some(code @ (10 | 4 | 7 | 8 | 11..=14)) => YuvMatrix::Unsupported(code),
            _ => YuvMatrix::Bt601,
        };
        YuvColor::specified(matrix, range)
    };
    match track.codec {
        VideoCodec::H264 => {
            let annex_b = avcc_to_annex_b(&track.config, &[], true).unwrap_or_default();
            match crate::video_bitstream::h264_color_from_annex_b(&annex_b) {
                Some(color) => resolve(color.matrix, color.full_range),
                None => YuvColor::default(),
            }
        }
        VideoCodec::Hevc => {
            let annex_b = hvcc_to_annex_b(&track.config, &[], true).unwrap_or_default();
            match crate::video_bitstream::hevc_color_from_annex_b(&annex_b) {
                Some(color) => resolve(color.matrix, color.full_range),
                None => YuvColor::default(),
            }
        }
        VideoCodec::Vp9 => match packets
            .iter()
            .find_map(|packet| crate::video_bitstream::vp9_color_from_keyframe(&packet.data))
        {
            Some(color) => resolve(Some(color.matrix), color.full_range),
            None => YuvColor::default(),
        },
        // AV1 frames signal their own colour; leave it unsignalled here so the
        // per-frame decoder metadata wins.
        _ => YuvColor::default(),
    }
}

#[cfg(test)]
#[allow(
    unused_imports,
    reason = "FPS estimator is used only by feature-gated video tests"
)]
pub(crate) use streaming::estimate_video_fps_from_packets;
pub(crate) use streaming::{
    decode_video_track_streaming, decode_video_track_streaming_ctrl,
    decode_video_track_streaming_with_cancel, nv12_buffer_len,
};

/// Keeps the reusable scratch planes exactly sized to the current frame. A
/// stream can change dimensions mid-decode (e.g. MJPEG); stale bytes from a
/// larger frame would violate the `Yuv420Source` plane-length contract and get
/// copied by `clone_yuv420_frame`. `truncate` shrinks without dropping the
/// allocation, so the next larger frame reuses it.
fn resize_yuv420_scratch_planes(scratch: &mut Yuv420Frame, luma_len: usize, chroma_len: usize) {
    if scratch.y.len() < luma_len {
        scratch.y.resize(luma_len, 0_u8);
    } else {
        scratch.y.truncate(luma_len);
    }
    if scratch.u.len() < chroma_len {
        scratch.u.resize(chroma_len, 0_u8);
    } else {
        scratch.u.truncate(chroma_len);
    }
    if scratch.v.len() < chroma_len {
        scratch.v.resize(chroma_len, 0_u8);
    } else {
        scratch.v.truncate(chroma_len);
    }
}

/// Streams a decoded track into reusable planar YUV 4:2:0 frames.
///
/// Exactly one scratch NV12 buffer and one scratch `Yuv420Frame` are reused for
/// the whole stream. The callback gets a borrow, so a temporal filter can drop
/// a frame without the caller ever copying its planes; only frames that are
/// actually kept need to be cloned into the retained frame set.
///
/// # Errors
///
/// Returns [`PipelineError`] for unsupported codecs, malformed geometry or a
/// callback error.
pub(crate) fn decode_video_track_yuv420_streaming<F>(
    path: &Path,
    track: &ContainerTrack,
    packets: &[ContainerPacket],
    source_working_limit: u64,
    mut on_frame: F,
) -> Result<(), PipelineError>
where
    F: FnMut(&Yuv420Frame) -> Result<(), PipelineError>,
{
    let mut nv12: Vec<u8> = Vec::new();
    let mut scratch = Yuv420Frame {
        width: 0,
        height: 0,
        y: Vec::new(),
        u: Vec::new(),
        v: Vec::new(),
        pts_us: 0,
        duration_us: 0,
        color: YuvColor::default(),
    };
    decode_video_track_streaming(path, track, packets, |info, pack| {
        let width = usize::try_from(info.width)
            .map_err(|_| decode_error(path, "video frame width exceeds usize"))?;
        let height = usize::try_from(info.height)
            .map_err(|_| decode_error(path, "video frame height exceeds usize"))?;
        // Reject a hostile coded geometry before this adapter grows its NV12
        // and planar scratch; a later budget error cannot undo the peak.
        let needed = u64::from(info.width)
            .saturating_mul(u64::from(info.height))
            .saturating_mul(8);
        if needed > source_working_limit {
            return Err(decode_error(
                path,
                format!(
                    "decoded frame scratch needs {needed} bytes, exceeding the {source_working_limit}-byte streaming working-set limit"
                ),
            ));
        }
        let length = nv12_buffer_len(info.width, info.height, width)?;
        if nv12.len() < length {
            nv12.resize(length, 0_u8);
        } else {
            nv12[..length].fill(0_u8);
        }
        pack(&mut nv12[..length], width)?;
        let luma_len = width.saturating_mul(height);
        let chroma_width = width / 2;
        let chroma_height = height / 2;
        let chroma_len = chroma_width.saturating_mul(chroma_height);
        resize_yuv420_scratch_planes(&mut scratch, luma_len, chroma_len);
        scratch.y[..luma_len].copy_from_slice(&nv12[..luma_len]);
        for row in 0..chroma_height {
            let uv_row = luma_len.saturating_add(row.saturating_mul(width));
            for col in 0..chroma_width {
                let at = uv_row.saturating_add(col.saturating_mul(2));
                if let (Some(u), Some(v), Some(src)) = (
                    scratch.u.get_mut(row * chroma_width + col),
                    scratch.v.get_mut(row * chroma_width + col),
                    nv12.get(at),
                ) {
                    *u = *src;
                    *v = nv12.get(at.saturating_add(1)).copied().unwrap_or(0);
                }
            }
        }
        scratch.width = info.width;
        scratch.height = info.height;
        scratch.pts_us = info.pts_us;
        scratch.duration_us = info.duration_us;
        scratch.color = info.color;
        on_frame(&scratch)
    })
}

/// Deep-copies one decoded frame, used only for frames that survive the
/// temporal filter.
#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
#[cfg(test)]
pub(crate) fn clone_yuv420_frame(frame: &Yuv420Frame) -> Yuv420Frame {
    Yuv420Frame {
        width: frame.width,
        height: frame.height,
        y: frame.y.clone(),
        u: frame.u.clone(),
        v: frame.v.clone(),
        pts_us: frame.pts_us,
        duration_us: frame.duration_us,
        color: frame.color,
    }
}

/// Splits an Annex-B byte stream into one packet per coded access unit,
/// grouping parameter sets and SEI with the VCL NAL that follows them.
#[cfg(any(
    feature = "video-cpu-h264-enc",
    feature = "video-cpu-vp9-enc",
    feature = "video-cpu-av1-enc"
))]
#[allow(
    dead_code,
    reason = "helper used only by feature-gated CPU video encoders"
)]
fn split_annex_b_access_units(data: &[u8], hevc: bool) -> Vec<Vec<u8>> {
    let mut starts = Vec::new();
    let mut idx = 0_usize;
    while idx.saturating_add(2) < data.len() {
        if data[idx] == 0 && data[idx + 1] == 0 && data[idx + 2] == 1 {
            starts.push(idx);
            idx = idx.saturating_add(3);
        } else {
            idx = idx.saturating_add(1);
        }
    }
    let mut units: Vec<Vec<u8>> = Vec::new();
    let mut current: Vec<u8> = Vec::new();
    let mut has_vcl = false;
    for (position, &start) in starts.iter().enumerate() {
        let end = starts
            .get(position.saturating_add(1))
            .copied()
            .unwrap_or(data.len());
        let payload_start = start
            .saturating_add(3)
            .saturating_add(usize::from(data.get(start.saturating_add(2)) == Some(&0)));
        let Some(header) = data.get(payload_start).copied() else {
            continue;
        };
        let nal_type = if hevc {
            (header >> 1) & 0x3F
        } else {
            header & 0x1F
        };
        let is_aud = if hevc { nal_type == 35 } else { nal_type == 9 };
        let is_vcl = if hevc {
            matches!(nal_type, 0..=21)
        } else {
            matches!(nal_type, 1 | 5)
        };
        if !current.is_empty() && (is_aud || (is_vcl && has_vcl)) {
            units.push(std::mem::take(&mut current));
            has_vcl = false;
        }
        let mut end_trimmed = end;
        while end_trimmed > payload_start && data[end_trimmed.saturating_sub(1)] == 0 {
            end_trimmed -= 1;
        }
        if end_trimmed > payload_start {
            current.extend_from_slice(&data[start..end_trimmed]);
        }
        has_vcl |= is_vcl;
    }
    if !current.is_empty() {
        units.push(current);
    }
    units
}

#[cfg(feature = "video-cpu-h264-enc")]
fn quality_to_h264_qp(quality: VideoQuality) -> u8 {
    let inv = u32::from(100_u8.saturating_sub(quality.get()));
    // Higher quality must mean a lower QP, matching the NVENC curve.
    let qp = 8_u32.saturating_add(inv.saturating_mul(43).saturating_add(50) / 100);
    u8::try_from(qp.clamp(1, 51)).unwrap_or(51)
}

#[cfg(feature = "video-cpu-vp9-enc")]
fn quality_to_vp9_qindex(quality: VideoQuality) -> u32 {
    let inv = u32::from(100_u8.saturating_sub(quality.get()));
    8_u32
        .saturating_add(inv.saturating_mul(200) / 100)
        .clamp(8, 208)
}

/// One H.264 access unit paired with its keyframe flag.
#[cfg(feature = "video-cpu-h264-enc")]
type H264Units = Vec<(Vec<u8>, bool)>;

#[cfg(feature = "video-cpu-h264-enc")]
fn h264_access_units(annex_b: &[u8]) -> H264Units {
    split_annex_b_access_units(annex_b, false)
        .into_iter()
        .map(|data| {
            let keyframe = is_h264_keyframe_annex_b(&data);
            (data, keyframe)
        })
        .collect()
}

#[cfg(feature = "video-cpu-av1-enc")]
fn quality_to_av1_quantizer(quality: VideoQuality) -> usize {
    usize::from(
        (100_u8.saturating_sub(quality.get()))
            .saturating_mul(2)
            .clamp(20, 200),
    )
}

/// Maps the signalled source colour to the `fc-yuv` converter inputs. An
/// unsupported matrix is rejected where RGB is produced, mirroring the
/// streaming path instead of silently using a different matrix.
fn mjpeg_color(
    path: &Path,
    color: YuvColor,
) -> Result<(SimdYuvRange, YuvStandardMatrix), PipelineError> {
    let matrix = match color.matrix {
        YuvMatrix::Bt601 => YuvStandardMatrix::Bt601,
        YuvMatrix::Bt709 => YuvStandardMatrix::Bt709,
        YuvMatrix::Bt2020 => YuvStandardMatrix::Bt2020,
        YuvMatrix::Unsupported(code) => {
            return Err(encode_error(
                path,
                format!("YUV→RGB conversion for matrix coefficient {code} is not supported"),
            ));
        }
    };
    let range = match color.range {
        YuvRange::Limited => SimdYuvRange::Limited,
        YuvRange::Full => SimdYuvRange::Full,
    };
    Ok((range, matrix))
}

/// Encodes decoded frames on the CPU into canonical container packets.
#[cfg(test)]
pub(crate) fn encode_video_cpu(
    path: &Path,
    frames: &[Yuv420Frame],
    mode: VideoEncodeMode,
    track_index: usize,
) -> Result<EncodedVideoStream, PipelineError> {
    encode_video_cpu_with_fps(path, frames, mode, track_index, None)
}

/// Same CPU encoder with an explicit output frame rate.
///
/// Passing `Some(fps)` makes the encoder and muxer advertise the exact rational
/// rate produced by a temporal filter instead of deriving one from packet
/// timestamps; `None` keeps the historical median-duration behaviour.
///
/// # Errors
///
/// Returns [`PipelineError`] for geometry, encoder or mux preparation errors.
#[cfg(test)]
pub(crate) fn encode_video_cpu_with_fps(
    path: &Path,
    frames: &[Yuv420Frame],
    mode: VideoEncodeMode,
    track_index: usize,
    output_fps: Option<RationalFps>,
) -> Result<EncodedVideoStream, PipelineError> {
    let (fps_num, fps_den) = match output_fps {
        Some(fps) => (fps.numerator(), fps.denominator()),
        None => CpuVideoStreamEncoder::fps_from_packets(
            &frames
                .iter()
                .map(|frame| ContainerPacket {
                    track: track_index,
                    pts: frame.pts_us,
                    dts: frame.pts_us,
                    duration: frame.duration_us,
                    keyframe: false,
                    data: Vec::new(),
                })
                .collect::<Vec<_>>(),
        ),
    };
    video_streaming_enc::encode_frames_cpu(path, frames, mode, track_index, fps_num, fps_den)
}

#[cfg(all(test, not(feature = "mobile-99-hw")))]
#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
mod tests {
    use std::path::PathBuf;
    use std::sync::mpsc;
    use std::thread;

    use super::*;

    // Legacy helpers retained only for the historical unit tests. They now
    // exercise the streaming encoder rather than a separate full-clip path.
    fn cpu_h264(
        path: &Path,
        frames: &[Yuv420Frame],
        rate_control: VideoRateControl,
        track_index: usize,
        fps_num: u32,
        fps_den: u32,
    ) -> Result<EncodedVideoStream, PipelineError> {
        video_streaming_enc::encode_frames_cpu(
            path,
            frames,
            VideoEncodeMode::CpuH264 { rate_control },
            track_index,
            fps_num,
            fps_den,
        )
    }

    fn cpu_mjpeg(
        path: &Path,
        frames: &[Yuv420Frame],
        quality: VideoQuality,
        track_index: usize,
        fps_num: u32,
        fps_den: u32,
    ) -> Result<EncodedVideoStream, PipelineError> {
        video_streaming_enc::encode_frames_cpu(
            path,
            frames,
            VideoEncodeMode::CpuMjpeg { quality },
            track_index,
            fps_num,
            fps_den,
        )
    }

    pub(super) fn synthetic_frames(width: u32, height: u32, count: usize) -> Vec<Yuv420Frame> {
        (0..count)
            .map(|index| {
                let y = (0..width.saturating_mul(height) as usize)
                    .map(|i| u8::try_from((i.saturating_add(index * 7)) % 251).unwrap_or(0))
                    .collect();
                let chroma = usize::try_from(width.div_ceil(2))
                    .unwrap_or(0)
                    .saturating_mul(usize::try_from(height.div_ceil(2)).unwrap_or(0));
                Yuv420Frame {
                    width,
                    height,
                    y,
                    u: vec![128_u8; chroma],
                    v: vec![120_u8; chroma],
                    pts_us: i64::try_from(index).unwrap_or(0) * 40_000,
                    duration_us: 40_000,
                    color: YuvColor::default(),
                }
            })
            .collect()
    }

    #[test]
    fn yuv420_scratch_planes_track_stream_dimension_changes() {
        let mut scratch = Yuv420Frame {
            width: 640,
            height: 480,
            y: vec![64_u8; 640 * 480],
            u: vec![128_u8; 320 * 240],
            v: vec![120_u8; 320 * 240],
            pts_us: 0,
            duration_us: 40_000,
            color: YuvColor::default(),
        };
        resize_yuv420_scratch_planes(&mut scratch, 640 * 480, 320 * 240);
        let y_capacity = scratch.y.capacity();
        let u_capacity = scratch.u.capacity();
        let v_capacity = scratch.v.capacity();
        assert_eq!(
            (scratch.y.len(), scratch.u.len(), scratch.v.len()),
            (307_200, 76_800, 76_800)
        );

        // MJPEG-style 640x480 -> 320x240 change: every plane must shrink.
        resize_yuv420_scratch_planes(&mut scratch, 320 * 240, 160 * 120);
        assert_eq!(
            (scratch.y.len(), scratch.u.len(), scratch.v.len()),
            (76_800, 19_200, 19_200)
        );
        assert!(scratch.y.capacity() >= y_capacity);
        assert!(scratch.u.capacity() >= u_capacity);
        assert!(scratch.v.capacity() >= v_capacity);
        let cloned = clone_yuv420_frame(&scratch);
        assert_eq!(
            (cloned.y.len(), cloned.u.len(), cloned.v.len()),
            (76_800, 19_200, 19_200)
        );

        // Growing again reuses the retained allocations and still fixes lengths.
        resize_yuv420_scratch_planes(&mut scratch, 640 * 480, 320 * 240);
        assert_eq!(
            (scratch.y.len(), scratch.u.len(), scratch.v.len()),
            (307_200, 76_800, 76_800)
        );
        assert!(scratch.y.capacity() >= y_capacity);
    }

    // Non-empty plane assertions document decoded-frame validity directly.
    #[allow(clippy::assert_is_empty)]
    fn assert_roundtrip(
        mode: VideoEncodeMode,
        width: u32,
        height: u32,
    ) -> Result<(), PipelineError> {
        let path = Path::new("video-codec-test");
        let frames = synthetic_frames(width, height, 4);
        let stream = encode_video_cpu(path, &frames, mode, 0)?;
        let decoded = decode_video_track(path, &stream.track, &stream.packets)?;
        assert_eq!(decoded.len(), 4);
        for frame in &decoded {
            assert_eq!((frame.width, frame.height), (width, height));
            assert!(!frame.y.is_empty());
            assert_eq!(
                frame.u.len(),
                usize::try_from(width / 2).unwrap_or(0) * usize::try_from(height / 2).unwrap_or(0)
            );
        }
        Ok(())
    }

    #[cfg(all(feature = "video-cpu-h264-enc", feature = "video-cpu-h264-dec"))]
    #[test]
    fn roundtrips_h264() -> Result<(), PipelineError> {
        assert_roundtrip(
            VideoEncodeMode::CpuH264 {
                rate_control: VideoRateControl::DEFAULT,
            },
            64,
            48,
        )
    }

    #[test]
    fn h264_parallel_gops_preserve_count_cadence_and_sps_pps() -> Result<(), PipelineError> {
        let path = Path::new("h264-parallel-gop");
        let frames = synthetic_frames(32, 24, 70);
        // 15 fps -> a one-second, 15-frame GOP, so 70 frames span five GOPs.
        let stream = cpu_h264(path, &frames, VideoRateControl::DEFAULT, 0, 15, 1)?;
        assert_eq!(
            stream.packets.len(),
            frames.len(),
            "one packet per source frame"
        );
        assert!(
            !stream.track.config.is_empty(),
            "the first parallel GOP must contribute an avcC record"
        );
        for (index, packet) in stream.packets.iter().enumerate() {
            assert_eq!(
                packet.keyframe,
                index % 15 == 0,
                "keyframe cadence broke at frame {index}"
            );
            assert!(!packet.data.is_empty(), "empty access unit at {index}");
        }
        let decoded = decode_video_track(path, &stream.track, &stream.packets)?;
        assert_eq!(
            decoded.len(),
            frames.len(),
            "every independently encoded GOP must decode"
        );
        Ok(())
    }

    #[test]
    fn h264_parallel_gops_with_higher_fps() -> Result<(), PipelineError> {
        let path = Path::new("h264-parallel-gop-60");
        let frames = synthetic_frames(32, 24, 130);
        let stream = cpu_h264(path, &frames, VideoRateControl::DEFAULT, 0, 60, 1)?;
        assert_eq!(stream.packets.len(), frames.len());
        for (index, packet) in stream.packets.iter().enumerate() {
            assert_eq!(
                packet.keyframe,
                index % 60 == 0,
                "keyframe cadence broke at frame {index}"
            );
        }
        Ok(())
    }

    #[test]
    fn roundtrips_vp9() -> Result<(), PipelineError> {
        assert_roundtrip(
            VideoEncodeMode::CpuVp9 {
                rate_control: VideoRateControl::DEFAULT,
            },
            64,
            48,
        )
    }

    #[cfg(all(feature = "video-cpu-av1-enc", feature = "video-cpu-av1-dec"))]
    #[test]
    fn roundtrips_av1() -> Result<(), PipelineError> {
        assert_roundtrip(
            VideoEncodeMode::CpuAv1 {
                rate_control: VideoRateControl::DEFAULT,
            },
            64,
            48,
        )
    }

    #[test]
    fn roundtrips_mjpeg() -> Result<(), PipelineError> {
        let path = Path::new("mjpeg-roundtrip");
        let frames = synthetic_frames(64, 48, 4);
        let stream = encode_video_cpu(
            path,
            &frames,
            VideoEncodeMode::CpuMjpeg {
                quality: VideoQuality::DEFAULT,
            },
            0,
        )?;
        assert_eq!(stream.track.codec, VideoCodec::Mjpeg);
        assert_eq!(stream.packets.len(), frames.len());
        for packet in &stream.packets {
            assert!(packet.keyframe, "every MJPEG frame must be a keyframe");
            assert_eq!(packet.dts, packet.pts, "MJPEG has no reorder delay");
            assert!(packet.data.starts_with(&[0xFF, 0xD8]));
            assert!(packet.data.ends_with(&[0xFF, 0xD9]));
        }
        let decoded = decode_video_track(path, &stream.track, &stream.packets)?;
        assert_eq!(decoded.len(), frames.len());
        for frame in &decoded {
            assert_eq!((frame.width, frame.height), (64, 48));
        }
        Ok(())
    }

    /// Removes every DHT marker segment, keeping the rest of the JPEG intact.
    fn strip_dht_segments(jpeg: &[u8]) -> Vec<u8> {
        let mut out = jpeg.get(..2).unwrap_or(&[]).to_vec(); // SOI
        let mut idx = 2_usize;
        while idx.saturating_add(4) <= jpeg.len() {
            if jpeg[idx] != 0xFF {
                break;
            }
            let marker = jpeg[idx.saturating_add(1)];
            let len = usize::from(u16::from_be_bytes([
                jpeg[idx.saturating_add(2)],
                jpeg[idx.saturating_add(3)],
            ]));
            let end = idx.saturating_add(2).saturating_add(len).min(jpeg.len());
            if marker == 0xC4 {
                idx = end;
                continue;
            }
            if marker == 0xDA {
                out.extend_from_slice(&jpeg[idx..]);
                return out;
            }
            out.extend_from_slice(&jpeg[idx..end]);
            idx = end;
        }
        out.extend_from_slice(jpeg.get(idx..).unwrap_or(&[]));
        out
    }

    #[test]
    fn dht_less_mjpeg_frames_decode_cleanly() -> Result<(), PipelineError> {
        let path = Path::new("mjpeg-dht-less");
        let frames = synthetic_frames(64, 48, 3);
        let stream = cpu_mjpeg(path, &frames, VideoQuality::DEFAULT, 0, 25, 1)?;
        let stripped = strip_dht_segments(&stream.packets[0].data);
        assert_ne!(stripped.len(), stream.packets[0].data.len());
        assert!(!stripped.windows(2).any(|pair| pair == [0xFF, 0xC4]));

        let mut rgb = Vec::new();
        let (width, height) = mjpeg_decode_rgb(path, &stripped, &mut rgb)?;
        assert_eq!((width, height), (64, 48));
        assert_eq!(rgb.len(), 64 * 48 * 3);

        let mut packets = stream.packets.clone();
        for packet in &mut packets {
            packet.data = strip_dht_segments(&packet.data);
        }
        let decoded = decode_video_track(path, &stream.track, &packets)?;
        assert_eq!(decoded.len(), frames.len());
        Ok(())
    }

    #[test]
    fn mjpeg_streaming_decode_packs_nv12() -> Result<(), PipelineError> {
        let path = Path::new("mjpeg-streaming");
        let frames = synthetic_frames(64, 48, 3);
        let stream = cpu_mjpeg(path, &frames, VideoQuality::DEFAULT, 0, 25, 1)?;
        let mut seen = 0_usize;
        decode_video_track_streaming(path, &stream.track, &stream.packets, |info, pack| {
            assert_eq!((info.width, info.height), (64, 48));
            let pitch = usize::try_from(info.width)
                .map_err(|_| decode_error(path, "frame width overflows usize"))?;
            let length = nv12_buffer_len(info.width, info.height, pitch)?;
            let mut nv12 = vec![0_u8; length];
            pack(&mut nv12, pitch)?;
            assert!(nv12.iter().any(|&byte| byte != 0));
            seen = seen.saturating_add(1);
            Ok(())
        })?;
        assert_eq!(seen, frames.len());
        Ok(())
    }

    #[test]
    fn malformed_and_oversized_mjpeg_packets_are_rejected() -> Result<(), PipelineError> {
        let path = Path::new("mjpeg-malformed");
        let mut rgb = Vec::new();
        // Wrong magic, truncated SOI, and truncated marker length.
        for packet in [
            &b"not a jpeg"[..],
            &[0xFF, 0xD8][..],
            &[0xFF, 0xD8, 0xFF, 0xC0, 0x00][..],
            &[0xFF, 0xD8, 0xFF, 0xC0, 0xFF, 0xFF, 0x01][..],
        ] {
            assert!(
                mjpeg_decode_rgb(path, packet, &mut rgb).is_err(),
                "malformed packet must be rejected"
            );
        }

        // A valid frame truncated mid-scan must not be decoded partially.
        let stream = cpu_mjpeg(
            path,
            &synthetic_frames(64, 48, 1),
            VideoQuality::DEFAULT,
            0,
            25,
            1,
        )?;
        let jpeg = &stream.packets[0].data;
        let half = jpeg.len() / 2;
        assert!(mjpeg_decode_rgb(path, &jpeg[..half], &mut rgb).is_err());

        // Oversized packets are rejected before any header parsing.
        let oversized = vec![0_u8; MJPEG_PACKET_CAP.saturating_add(1)];
        assert!(mjpeg_decode_rgb(path, &oversized, &mut rgb).is_err());
        Ok(())
    }

    #[test]
    fn mjpeg_encode_rejects_oversized_axis() {
        let path = Path::new("mjpeg-oversized-axis");
        // Well under the pixel cap, but the decoder would refuse this width.
        let frames = vec![Yuv420Frame {
            width: 10_000,
            height: 2,
            y: vec![0; 20_000],
            u: vec![128; 5_000],
            v: vec![128; 5_000],
            pts_us: 0,
            duration_us: 40_000,
            color: YuvColor::default(),
        }];
        assert!(matches!(
            cpu_mjpeg(path, &frames, VideoQuality::DEFAULT, 0, 25, 1),
            Err(PipelineError::EncodeFailed { .. })
        ));
    }

    #[test]
    fn mjpeg_encode_uses_signalled_source_colour() -> Result<(), PipelineError> {
        let path = Path::new("mjpeg-colour");
        let frames = synthetic_frames(64, 48, 1);
        let default = cpu_mjpeg(path, &frames, VideoQuality::DEFAULT, 0, 25, 1)?;
        let mut bt709 = frames.clone();
        bt709[0].color = YuvColor::specified(YuvMatrix::Bt709, YuvRange::Limited);
        let signalled = cpu_mjpeg(path, &bt709, VideoQuality::DEFAULT, 0, 25, 1)?;
        assert_ne!(
            default.packets[0].data, signalled.packets[0].data,
            "BT.709 planes must not be encoded as BT.601"
        );
        let mut unsupported = frames.clone();
        unsupported[0].color = YuvColor::specified(YuvMatrix::Unsupported(10), YuvRange::Limited);
        assert!(matches!(
            cpu_mjpeg(path, &unsupported, VideoQuality::DEFAULT, 0, 25, 1),
            Err(PipelineError::EncodeFailed { .. })
        ));
        Ok(())
    }

    #[test]
    fn mjpeg_encode_rejects_oversized_jpeg_packet() -> Result<(), PipelineError> {
        let path = Path::new("mjpeg-oversized-jpeg");
        // 4096x4096 is the largest frame the pixel cap allows; high-entropy
        // content at quality 100 encodes above the 16 MiB packet cap.
        let mut state = 1_u32;
        let mut noise = |len: usize| -> Vec<u8> {
            (0..len)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    u8::try_from(state >> 24).unwrap_or(0)
                })
                .collect()
        };
        let side = usize::try_from(MJPEG_MAX_DIMENSION).unwrap_or(0) / 2;
        let frame = Yuv420Frame {
            width: u32::try_from(side).map_err(|_| encode_error(path, "side width"))?,
            height: u32::try_from(side).map_err(|_| encode_error(path, "side height"))?,
            y: noise(side.saturating_mul(side)),
            u: noise(side.saturating_mul(side) / 4),
            v: noise(side.saturating_mul(side) / 4),
            pts_us: 0,
            duration_us: 40_000,
            color: YuvColor::default(),
        };
        let quality = VideoQuality::new(VideoQuality::MAX)
            .map_err(|err| encode_error(path, format!("quality: {err}")))?;
        assert!(matches!(
            cpu_mjpeg(path, &[frame], quality, 0, 25, 1),
            Err(PipelineError::EncodeFailed { .. })
        ));
        Ok(())
    }

    #[test]
    fn rejects_odd_dimensions() {
        let frames = synthetic_frames(65, 48, 2);
        let result = encode_video_cpu(
            Path::new("odd.mp4"),
            &frames,
            VideoEncodeMode::CpuH264 {
                rate_control: VideoRateControl::DEFAULT,
            },
            0,
        );
        assert!(matches!(result, Err(PipelineError::EncodeFailed { .. })));
    }

    #[cfg(feature = "video-cpu-h265-dec")]
    #[test]
    fn hevc_reordered_b_frame_uses_its_own_timestamp_and_duration() -> Result<(), HevcError> {
        let packet = |pts: i64, duration: u64| ContainerPacket {
            track: 0,
            pts,
            dts: pts,
            duration,
            keyframe: true,
            data: Vec::new(),
        };
        // Decode order I (0 µs), P (80 ms), B (40 ms): the B picture is
        // emitted while the P access unit is pushed, so packet.pts is wrong.
        let packets = [
            packet(0, 40_000),
            packet(80_000, 40_000),
            packet(40_000, 33_333),
        ];
        let mapping = hevc_pts_to_packet(&packets);
        let sps = fc_h265::ps::Sps {
            width: 16,
            height: 16,
            ctb_size: 16,
            log2_ctb_size: 4,
            log2_min_cb_size: 3,
            chroma_format_idc: 1,
            bit_depth_luma: 8,
            bit_depth_chroma: 8,
            ..fc_h265::ps::Sps::default()
        };
        let pic = fc_h265::dec::Picture::try_new_from_sps(&sps, 2, Some(40_000))?;
        let mut frame = HevcFrame::from_picture(std::sync::Arc::new(pic));
        let pts = hevc_picture_pts(&frame, 80_000);
        assert_eq!(pts, 40_000);
        assert_eq!(
            hevc_picture_duration(pts, &packets, &mapping, 40_000),
            33_333
        );
        // Only a picture without its own PTS falls back, and the same mapping
        // supplies the duration during flush.
        frame.pts = None;
        let flushed = hevc_picture_pts(&frame, 120_000);
        assert_eq!(flushed, 120_000);
        assert_eq!(
            hevc_picture_duration(flushed, &packets, &mapping, 40_000),
            40_000
        );
        Ok(())
    }

    #[cfg(not(feature = "nvenc"))]
    #[test]
    fn nvenc_video_fails_explicitly_without_feature() {
        use fastconv_domain::GpuBackend;
        let track = ContainerTrack {
            codec: VideoCodec::H264,
            width: Some(256),
            height: Some(144),
            channels: None,
            sample_rate: None,
            config: Vec::new(),
            timescale: US_TIMESCALE,
            presentation_edit: None,
            pcm_format: None,
        };
        for mode in [
            VideoEncodeMode::NvencH264 {
                rate_control: VideoRateControl::DEFAULT,
            },
            VideoEncodeMode::NvencHevc {
                rate_control: VideoRateControl::DEFAULT,
            },
        ] {
            let result = crate::gpu::nvenc::encode_video_nvenc_streaming_with_filter(
                Path::new("nvenc.mp4"),
                &track,
                &[],
                mode,
                0,
                &crate::filter_hook::NoopSpatialFilter,
                || Ok(()),
            );
            assert!(matches!(
                result,
                Err(PipelineError::GpuBackendFailed {
                    backend: GpuBackend::Nvenc,
                    ..
                })
            ));
        }
    }

    #[cfg(feature = "nvenc")]
    fn assert_nvenc_quality_scales_bitrate(
        path: &Path,
        source: &EncodedVideoStream,
        codec: VideoCodec,
    ) -> Result<(), PipelineError> {
        let low = VideoQuality::new(40).unwrap_or(VideoQuality::DEFAULT);
        let high = VideoQuality::new(90).unwrap_or(VideoQuality::DEFAULT);
        let make_mode = |quality| match codec {
            VideoCodec::H264 => Ok(VideoEncodeMode::NvencH264 {
                rate_control: VideoRateControl::Quality(quality),
            }),
            VideoCodec::Hevc => Ok(VideoEncodeMode::NvencHevc {
                rate_control: VideoRateControl::Quality(quality),
            }),
            _ => Err(PipelineError::WorkerPanicked),
        };
        let encoded_bytes = |mode| -> Result<u64, PipelineError> {
            let (stream, _, _) = crate::gpu::nvenc::encode_video_nvenc_streaming_with_filter(
                path,
                &source.track,
                &source.packets,
                mode,
                0,
                &crate::filter_hook::NoopSpatialFilter,
                || Ok(()),
            )?;
            Ok(stream
                .packets
                .iter()
                .map(|packet| u64::try_from(packet.data.len()).unwrap_or(u64::MAX))
                .sum())
        };
        let low_bytes = encoded_bytes(make_mode(low)?)?;
        let high_bytes = encoded_bytes(make_mode(high)?)?;
        assert!(
            high_bytes > low_bytes,
            "{codec}: quality 90 ({high_bytes} bytes) must exceed quality 40 ({low_bytes} bytes)"
        );
        Ok(())
    }

    #[cfg(feature = "nvenc")]
    fn assert_nvenc_bitrate_roundtrip(
        path: &Path,
        source: &EncodedVideoStream,
        codec: VideoCodec,
        frame_count: usize,
    ) -> Result<(), PipelineError> {
        let low = fastconv_domain::VideoBitrate::new(200_000)
            .map_err(|err| encode_error(path, err.to_string()))?;
        let high = fastconv_domain::VideoBitrate::new(4_000_000)
            .map_err(|err| encode_error(path, err.to_string()))?;
        let make_mode = |bitrate| match codec {
            VideoCodec::H264 => Ok(VideoEncodeMode::NvencH264 {
                rate_control: VideoRateControl::Bitrate(bitrate),
            }),
            VideoCodec::Hevc => Ok(VideoEncodeMode::NvencHevc {
                rate_control: VideoRateControl::Bitrate(bitrate),
            }),
            _ => Err(PipelineError::WorkerPanicked),
        };
        let encoded = |bitrate| -> Result<(u64, usize), PipelineError> {
            let (stream, frames, _) = crate::gpu::nvenc::encode_video_nvenc_streaming_with_filter(
                path,
                &source.track,
                &source.packets,
                make_mode(bitrate)?,
                0,
                &crate::filter_hook::NoopSpatialFilter,
                || Ok(()),
            )?;
            let decoded = decode_video_track(path, &stream.track, &stream.packets)?;
            assert_eq!(decoded.len(), frame_count, "{codec} decoded frame count");
            assert_eq!(
                usize::try_from(frames).unwrap_or(0),
                frame_count,
                "{codec} encoded frame count"
            );
            let bytes = stream
                .packets
                .iter()
                .map(|packet| u64::try_from(packet.data.len()).unwrap_or(u64::MAX))
                .sum();
            Ok((bytes, stream.packets.len()))
        };
        let (low_bytes, low_packets) = encoded(low)?;
        let (high_bytes, high_packets) = encoded(high)?;
        assert!(
            low_packets > 0 && high_packets > 0,
            "{codec}: bitrate modes produced no packets"
        );
        assert!(
            high_bytes > low_bytes,
            "{codec}: 4M bitrate ({high_bytes} bytes) must exceed 200k ({low_bytes} bytes)"
        );
        Ok(())
    }

    #[cfg(feature = "nvenc")]
    #[test]
    fn nvenc_bitrate_roundtrips_h264_and_hevc() -> Result<(), PipelineError> {
        if !crate::gpu::cuda_driver::test_cuda_available() {
            return Ok(());
        }
        let path = Path::new("nvenc-bitrate.mp4");
        let frames = synthetic_frames(256, 144, 24);
        let frame_count = frames.len();
        let source = encode_video_cpu(
            path,
            &frames,
            VideoEncodeMode::CpuH264 {
                rate_control: VideoRateControl::DEFAULT,
            },
            0,
        )?;
        for codec in [VideoCodec::H264, VideoCodec::Hevc] {
            assert_nvenc_bitrate_roundtrip(path, &source, codec, frame_count)?;
        }
        Ok(())
    }

    #[cfg(feature = "nvenc")]
    fn assert_forced_nvenc_b_frames_roundtrip(
        path: &Path,
        source: &EncodedVideoStream,
        mode: VideoEncodeMode,
        codec: VideoCodec,
        frame_count: usize,
    ) -> Result<(), PipelineError> {
        if !crate::gpu::nvenc::codec_supports_b_frames(codec)? {
            return Ok(());
        }
        // With `disableBadapt = 1`, NVENC guarantees B-frame placement on
        // B-frame-capable GPUs, so decode-order PTS inversions and display-order
        // decode reordering are deterministically verified.
        let (forced_stream, forced_count, _) =
            crate::gpu::nvenc::encode_video_nvenc_streaming_forced_b_frames(
                path,
                &source.track,
                &source.packets,
                mode,
                0,
                || Ok(()),
            )?;
        assert_eq!(forced_count, u64::try_from(frame_count).unwrap_or(0));
        assert_eq!(forced_stream.packets.len(), frame_count);
        let mut forced_max_pts: Option<i64> = None;
        let mut forced_inversion = false;
        for (index, packet) in forced_stream.packets.iter().enumerate() {
            assert!(packet.dts <= packet.pts);
            if index > 0 {
                assert!(packet.dts > forced_stream.packets[index - 1].dts);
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
            "{codec}: forced B-frame mode (`disableBadapt = 1`) must emit PTS inversions in decode order"
        );
        let forced_decoded =
            decode_video_track(path, &forced_stream.track, &forced_stream.packets)?;
        assert_eq!(forced_decoded.len(), frame_count);
        for (index, frame) in forced_decoded.iter().enumerate() {
            if index > 0 {
                assert!(
                    frame.pts_us > forced_decoded[index - 1].pts_us,
                    "{codec}: forced B-frame decoded frames must be in display order"
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "nvenc")]
    #[test]
    fn roundtrips_nvenc_h264_and_hevc() -> Result<(), PipelineError> {
        // The encode itself probes CUDA device 0. Skip only that expected
        // no-device condition; a real device must still surface encode errors.
        if !crate::gpu::cuda_driver::test_cuda_available() {
            return Ok(());
        }
        let path = Path::new("nvenc-video.mp4");
        // 24 frames give NVENC enough lookahead and GOP depth to emit real
        // B-frame reordering rather than a single IPPP anchor.
        let frames = synthetic_frames(256, 144, 24);
        let source = encode_video_cpu(
            path,
            &frames,
            VideoEncodeMode::CpuH264 {
                rate_control: VideoRateControl::DEFAULT,
            },
            0,
        )?;
        for (mode, codec) in [
            (
                VideoEncodeMode::NvencH264 {
                    rate_control: VideoRateControl::DEFAULT,
                },
                VideoCodec::H264,
            ),
            (
                VideoEncodeMode::NvencHevc {
                    rate_control: VideoRateControl::DEFAULT,
                },
                VideoCodec::Hevc,
            ),
        ] {
            let (stream, frames_encoded, _device) =
                crate::gpu::nvenc::encode_video_nvenc_streaming_with_filter(
                    path,
                    &source.track,
                    &source.packets,
                    mode,
                    0,
                    &crate::filter_hook::NoopSpatialFilter,
                    || Ok(()),
                )?;
            assert_eq!(stream.track.codec, codec);
            assert_eq!(frames_encoded, u64::try_from(frames.len()).unwrap_or(0));
            assert_eq!(
                stream.packets.len(),
                frames.len(),
                "{codec}: every input frame must produce exactly one packet"
            );
            let mut max_pts_seen: Option<i64> = None;
            let mut has_pts_inversion = false;
            for (index, packet) in stream.packets.iter().enumerate() {
                assert!(
                    packet.dts <= packet.pts,
                    "{codec}: packet {index} has dts {} > pts {}",
                    packet.dts,
                    packet.pts
                );
                if index > 0 {
                    assert!(
                        packet.dts > stream.packets[index - 1].dts,
                        "{codec}: DTS must increase at packet {index}"
                    );
                }
                if let Some(prev_max) = max_pts_seen
                    && packet.pts < prev_max
                {
                    has_pts_inversion = true;
                }
                max_pts_seen = Some(max_pts_seen.map_or(packet.pts, |m| m.max(packet.pts)));
            }
            // Production NVENC leaves adaptive B-frame placement enabled under
            // lookahead, so an inversion is optional here, but DTS may lag PTS
            // only when an actual presentation-order inversion occurred.
            let any_dts_lag = stream.packets.iter().any(|packet| packet.dts < packet.pts);
            assert_eq!(
                any_dts_lag, has_pts_inversion,
                "{codec}: DTS lag must match actual PTS inversions"
            );
            let decoded = decode_video_track(path, &stream.track, &stream.packets)?;
            assert_eq!(decoded.len(), frames.len());
            for (index, frame) in decoded.iter().enumerate() {
                assert_eq!((frame.width, frame.height), (256, 144));
                if index > 0 {
                    assert!(
                        frame.pts_us > decoded[index - 1].pts_us,
                        "{codec}: decoded frames must be in display order"
                    );
                }
            }
            assert_forced_nvenc_b_frames_roundtrip(path, &source, mode, codec, frames.len())?;
            assert_nvenc_quality_scales_bitrate(path, &source, codec)?;
        }
        Ok(())
    }

    #[cfg(feature = "video-cpu-h264-dec")]
    #[test]
    fn h264_reorder_preserves_presentation_order_for_open_gop_leading_pictures()
    -> Result<(), PipelineError> {
        // Open-GOP sequence where a sync-marked picture (PTS 200) is followed in
        // decode order by a leading picture (PTS 110) earlier than a previously
        // decoded frame (PTS 120). A keyframe-triggered flush would emit 120
        // before 110; suffix-min-PTS holds 120 until 110 arrives.
        let pkt = |pts: i64, dts: i64, keyframe: bool| ContainerPacket {
            track: 0,
            pts,
            dts,
            duration: 40_000,
            keyframe,
            data: Vec::new(),
        };
        let packets = vec![
            pkt(0, 0, true),
            pkt(120, 40, false),
            pkt(40, 80, false),
            pkt(80, 120, false),
            pkt(200, 160, true),
            pkt(110, 200, false),
            pkt(160, 240, false),
        ];
        let ordered = decode_order(&packets);
        assert!(has_b_frame_reordering(&ordered));
        let future_mins = suffix_min_pts(&ordered);
        let mut reorder = Vec::new();
        let mut emitted = Vec::new();
        for (index, packet) in ordered.iter().enumerate() {
            reorder.push(Yuv420Frame {
                width: 2,
                height: 2,
                y: vec![0; 4],
                u: vec![128; 1],
                v: vec![128; 1],
                pts_us: packet.pts,
                duration_us: packet.duration,
                color: YuvColor::default(),
            });
            let future_min = future_mins.get(index + 1).copied();
            drain_ready_h264_reorder_vec(
                Path::new("open-gop.mkv"),
                &mut reorder,
                future_min,
                &mut emitted,
            )?;
        }
        flush_h264_reorder_vec(&mut reorder, &mut emitted);
        let pts_out: Vec<i64> = emitted.iter().map(|frame| frame.pts_us).collect();
        assert_eq!(pts_out, vec![0, 40, 80, 110, 120, 160, 200]);
        Ok(())
    }

    #[cfg(feature = "video-cpu-h264-dec")]
    #[test]
    fn h264_reorder_rejects_unprovable_order_at_dpb_cap() {
        // 17 buffered frames with a later decode-order PTS of 0: the earliest
        // buffered frame (10) is not yet provably in presentation order, so the
        // DPB cap must produce an explicit decode error instead of emitting it.
        let mut reorder: Vec<Yuv420Frame> = (1_i64..=17)
            .map(|index| Yuv420Frame {
                width: 2,
                height: 2,
                y: vec![0; 4],
                u: vec![128; 1],
                v: vec![128; 1],
                pts_us: index * 10,
                duration_us: 10,
                color: YuvColor::default(),
            })
            .collect();
        let mut emitted = Vec::new();
        let result = drain_ready_h264_reorder_vec(
            Path::new("dpb-cap.mkv"),
            &mut reorder,
            Some(0),
            &mut emitted,
        );
        assert!(matches!(result, Err(PipelineError::DecodeFailed { .. })));
        assert_eq!(emitted.len(), 0);
    }

    /// Packs a streamed NV12 frame back into `Yuv420Frame` so the two decode
    /// paths can be compared byte-for-byte, including row padding.
    fn unpack_streamed_frame(
        path: &Path,
        info: DecodedFrameInfo,
        nv12: &[u8],
        pitch: usize,
    ) -> Result<Yuv420Frame, PipelineError> {
        let frame_width = usize::try_from(info.width).unwrap_or(0);
        let frame_height = usize::try_from(info.height).unwrap_or(0);
        let chroma_width = frame_width / 2;
        let chroma_height = frame_height / 2;
        let mut y_plane = vec![0_u8; frame_width.saturating_mul(frame_height)];
        let mut u_plane = vec![0_u8; chroma_width.saturating_mul(chroma_height)];
        let mut v_plane = vec![0_u8; chroma_width.saturating_mul(chroma_height)];
        for row in 0..frame_height {
            let start = row * pitch;
            let src = nv12
                .get(start..start.saturating_add(frame_width))
                .ok_or_else(|| decode_error(path, "streamed Y row out of bounds"))?;
            let y_row = y_plane
                .get_mut(row * frame_width..row * frame_width + frame_width)
                .ok_or_else(|| decode_error(path, "streamed Y destination out of bounds"))?;
            y_row.copy_from_slice(src);
            let padding = nv12
                .get(start.saturating_add(frame_width)..start.saturating_add(pitch))
                .ok_or_else(|| decode_error(path, "streamed Y padding out of bounds"))?;
            assert!(
                padding.iter().all(|&byte| byte == 0),
                "streaming decoder touched row padding"
            );
        }
        for row in 0..chroma_height {
            let start = frame_height * pitch + row * pitch;
            let src = nv12
                .get(start..start.saturating_add(frame_width))
                .ok_or_else(|| decode_error(path, "streamed UV row out of bounds"))?;
            for (sample_index, pair) in src.as_chunks::<2>().0.iter().enumerate() {
                u_plane[row * chroma_width + sample_index] = pair[0];
                v_plane[row * chroma_width + sample_index] = pair[1];
            }
            let padding = nv12
                .get(start.saturating_add(frame_width)..start.saturating_add(pitch))
                .ok_or_else(|| decode_error(path, "streamed UV padding out of bounds"))?;
            assert!(
                padding.iter().all(|&byte| byte == 0),
                "streaming decoder touched chroma padding"
            );
        }
        Ok(Yuv420Frame {
            width: info.width,
            height: info.height,
            y: y_plane,
            u: u_plane,
            v: v_plane,
            pts_us: info.pts_us,
            duration_us: info.duration_us,
            color: info.color,
        })
    }

    #[cfg(all(
        feature = "video-cpu-av1-enc",
        feature = "video-cpu-av1-dec",
        feature = "video-cpu-h264-enc",
        feature = "video-cpu-h264-dec",
        feature = "video-cpu-vp9-enc",
        feature = "video-cpu-vp9-dec"
    ))]
    #[test]
    fn streaming_nv12_matches_buffered_decode_for_av1_h264_vp9() -> Result<(), PipelineError> {
        let path = Path::new("video-codec-streaming-test");
        let (width, height) = (64_u32, 48_u32);
        let pitch = usize::try_from(width).unwrap_or(0) + 64;
        let frames = synthetic_frames(width, height, 4);
        for mode in [
            VideoEncodeMode::CpuAv1 {
                rate_control: VideoRateControl::DEFAULT,
            },
            VideoEncodeMode::CpuH264 {
                rate_control: VideoRateControl::DEFAULT,
            },
            VideoEncodeMode::CpuVp9 {
                rate_control: VideoRateControl::DEFAULT,
            },
        ] {
            let stream = encode_video_cpu(path, &frames, mode, 0)?;
            let buffered = decode_video_track(path, &stream.track, &stream.packets)?;
            let mut streamed = Vec::new();
            decode_video_track_streaming(path, &stream.track, &stream.packets, |info, pack| {
                let length = nv12_buffer_len(info.width, info.height, pitch)?;
                let mut dst = vec![0_u8; length];
                pack(&mut dst, pitch)?;
                streamed.push(unpack_streamed_frame(path, info, &dst, pitch)?);
                Ok(())
            })?;
            // This test compares decoded pixels, not colour metadata: AV1
            // signals colour per frame on the streaming path while the buffered
            // frame carries the track default.
            let without_color = |frames: &[Yuv420Frame]| -> Vec<Yuv420Frame> {
                frames
                    .iter()
                    .cloned()
                    .map(|mut frame| {
                        frame.color = YuvColor::default();
                        frame
                    })
                    .collect()
            };
            assert_eq!(without_color(&streamed), without_color(&buffered));
        }
        Ok(())
    }

    #[test]
    fn streaming_decode_stops_immediately_on_callback_error() -> Result<(), PipelineError> {
        let path = Path::new("video-codec-streaming-error");
        let frames = synthetic_frames(64, 48, 4);
        let stream = encode_video_cpu(
            path,
            &frames,
            VideoEncodeMode::CpuH264 {
                rate_control: VideoRateControl::DEFAULT,
            },
            0,
        )?;
        let mut calls = 0_usize;
        let result = decode_video_track_streaming(path, &stream.track, &stream.packets, |_, _| {
            calls = calls.saturating_add(1);
            Err(PipelineError::EncodeFailed {
                path: path.to_path_buf(),
                reason: "stop decoding".to_string(),
            })
        });
        assert!(matches!(result, Err(PipelineError::EncodeFailed { .. })));
        assert_eq!(calls, 1);
        Ok(())
    }

    #[test]
    fn streaming_nv12_rejects_insufficient_pitch_or_buffer() -> Result<(), PipelineError> {
        let path = Path::new("video-codec-streaming-bounds");
        let frames = synthetic_frames(64, 48, 2);
        let stream = encode_video_cpu(
            path,
            &frames,
            VideoEncodeMode::CpuH264 {
                rate_control: VideoRateControl::DEFAULT,
            },
            0,
        )?;
        let mut checked = 0_usize;
        decode_video_track_streaming(path, &stream.track, &stream.packets, |info, pack| {
            let width = usize::try_from(info.width).unwrap_or(0);
            let valid_pitch = width + 8;
            let valid_len = nv12_buffer_len(info.width, info.height, valid_pitch)?;

            let mut short_pitch = vec![0_u8; valid_len];
            let invalid = pack(&mut short_pitch, width.saturating_sub(2));
            assert!(matches!(invalid, Err(PipelineError::DecodeFailed { .. })));

            let mut short_buffer = vec![0_u8; valid_len.saturating_sub(1)];
            let invalid = pack(&mut short_buffer, valid_pitch);
            assert!(matches!(invalid, Err(PipelineError::DecodeFailed { .. })));

            let mut valid = vec![0_u8; valid_len];
            assert!(pack(&mut valid, valid_pitch).is_ok());
            checked = checked.saturating_add(1);
            Ok(())
        })?;
        assert!(checked > 0);
        Ok(())
    }

    #[test]
    fn estimates_fps_from_packet_durations() {
        let packet = |duration: u64| ContainerPacket {
            track: 0,
            pts: 0,
            dts: 0,
            duration,
            keyframe: true,
            data: Vec::new(),
        };
        assert_eq!(estimate_video_fps_from_packets(&[packet(16_666)]), 60);
        assert_eq!(estimate_video_fps_from_packets(&[packet(16_667)]), 60);
        assert_eq!(estimate_video_fps_from_packets(&[packet(33_333)]), 30);
        assert_eq!(estimate_video_fps_from_packets(&[packet(33_334)]), 30);
        assert_eq!(estimate_video_fps_from_packets(&[packet(40_000)]), 25);
        assert_eq!(estimate_video_fps_from_packets(&[packet(41_667)]), 24);
        assert_eq!(estimate_video_fps_from_packets(&[]), 30);
        assert_eq!(estimate_video_fps_from_packets(&[packet(1)]), 240);
    }

    fn h264_avcc_with_vui(full_range: bool, matrix: Option<u8>) -> Vec<u8> {
        // Minimal baseline 16x16 SPS + VUI colour fields packed MSB-first.
        let mut bits: Vec<u8> = Vec::new();
        let mut push_bits = |value: u32, count: usize| {
            for shift in (0..count).rev() {
                bits.push(u8::try_from((value >> shift) & 1).unwrap_or(0));
            }
        };
        let push_ue = |bits: &mut Vec<u8>, value: u32| {
            let code = value.saturating_add(1);
            let bit_len = usize::try_from(32 - code.leading_zeros()).unwrap_or(1);
            for _ in 0..bit_len.saturating_sub(1) {
                bits.push(0);
            }
            for shift in (0..bit_len).rev() {
                bits.push(u8::try_from((code >> shift) & 1).unwrap_or(0));
            }
        };
        push_bits(0x42, 8); // profile_idc
        push_bits(0, 8); // constraints
        push_bits(30, 8); // level_idc
        push_ue(&mut bits, 0); // sps_id
        push_ue(&mut bits, 4); // log2_max_frame_num_minus4
        push_ue(&mut bits, 0); // pic_order_cnt_type
        push_ue(&mut bits, 4); // log2_max_pic_order_cnt_lsb_minus4
        push_ue(&mut bits, 1); // max_num_ref_frames
        bits.push(0); // gaps_in_frame_num_value_allowed_flag
        push_ue(&mut bits, 0); // width_mbs_minus1
        push_ue(&mut bits, 0); // height_map_units_minus1
        bits.push(1); // frame_mbs_only_flag
        bits.push(1); // direct_8x8_inference_flag
        bits.push(0); // frame_cropping_flag
        bits.push(1); // vui_parameters_present_flag
        bits.push(0); // aspect_ratio_info_present_flag
        bits.push(0); // overscan_info_present_flag
        bits.push(1); // video_signal_type_present_flag
        for bit in [1_u8, 0, 1] {
            bits.push(bit); // video_format = 5 (unspecified)
        }
        bits.push(u8::from(full_range));
        if let Some(matrix_coeffs) = matrix {
            bits.push(1); // colour_description_present_flag
            for byte in [2_u8, 2, matrix_coeffs] {
                for shift in (0..8).rev() {
                    bits.push((byte >> shift) & 1);
                }
            }
        } else {
            bits.push(0); // colour_description_present_flag
        }
        bits.push(1); // rbsp_stop_one_bit
        let mut sps_rbsp = Vec::new();
        for chunk in bits.chunks(8) {
            let mut byte = 0_u8;
            for (i, &bit) in chunk.iter().enumerate() {
                byte |= bit << (7 - i);
            }
            sps_rbsp.push(byte);
        }
        let mut annex_b = vec![0, 0, 0, 1, 0x67];
        annex_b.extend_from_slice(&sps_rbsp);
        annex_b.extend_from_slice(&[0, 0, 0, 1, 0x68, 0xCE]);
        extract_avcc_from_annex_b(&annex_b).unwrap_or_default()
    }

    #[test]
    fn source_color_preserves_range_and_flags_unsupported_rgb_matrices() {
        let make_track = |config| ContainerTrack {
            codec: VideoCodec::H264,
            width: Some(16),
            height: Some(16),
            channels: None,
            sample_rate: None,
            config,
            timescale: US_TIMESCALE,
            presentation_edit: None,
            pcm_format: None,
        };

        // Full range without colour_description keeps BT.601 default matrix + Full range.
        let full_only = make_track(h264_avcc_with_vui(true, None));
        assert_eq!(
            source_color(&full_only, &[]),
            YuvColor::specified(YuvMatrix::Bt601, YuvRange::Full)
        );

        // Matrix coefficient 9 stays on BT.2020 non-constant luminance.
        let bt2020_ncl = make_track(h264_avcc_with_vui(false, Some(9)));
        assert_eq!(
            source_color(&bt2020_ncl, &[]),
            YuvColor::specified(YuvMatrix::Bt2020, YuvRange::Limited)
        );

        // Unsupported matrices are carried (with their range) past NV12 delivery;
        // only the RGB conversion rejects them.
        let constant_luminance = make_track(h264_avcc_with_vui(false, Some(10)));
        assert_eq!(
            source_color(&constant_luminance, &[]),
            YuvColor::specified(YuvMatrix::Unsupported(10), YuvRange::Limited)
        );
        let smpte_240m = make_track(h264_avcc_with_vui(true, Some(7)));
        assert_eq!(
            source_color(&smpte_240m, &[]),
            YuvColor::specified(YuvMatrix::Unsupported(7), YuvRange::Full)
        );
    }

    #[cfg(feature = "video-cpu-av1-dec")]
    #[test]
    fn av1_color_preserves_range_when_matrix_is_unspecified() {
        use fc_av1_dec::managed::MatrixCoefficients as Mc;
        for matrix in [Mc::Unspecified, Mc::Reserved] {
            assert_eq!(
                streaming::av1_color(matrix, YuvRange::Full),
                YuvColor::specified(YuvMatrix::Bt601, YuvRange::Full)
            );
            assert_eq!(
                streaming::av1_color(matrix, YuvRange::Limited),
                YuvColor::specified(YuvMatrix::Bt601, YuvRange::Limited)
            );
        }
        assert_eq!(
            streaming::av1_color(Mc::BT709, YuvRange::Full),
            YuvColor::specified(YuvMatrix::Bt709, YuvRange::Full)
        );
    }

    fn smooth_frames(width: u32, height: u32, count: usize) -> Vec<Yuv420Frame> {
        let w = usize::try_from(width).unwrap_or(0);
        let h = usize::try_from(height).unwrap_or(0);
        (0..count)
            .map(|index| {
                let y = (0..w.saturating_mul(h))
                    .map(|i| {
                        let value = i
                            .saturating_add(i / w.max(1))
                            .saturating_add(index.saturating_mul(3));
                        u8::try_from(value % 256).unwrap_or(0)
                    })
                    .collect();
                let chroma = (w / 2).saturating_mul(h / 2);
                Yuv420Frame {
                    width,
                    height,
                    y,
                    u: vec![128_u8; chroma],
                    v: vec![120_u8; chroma],
                    pts_us: i64::try_from(index).unwrap_or(0).saturating_mul(40_000),
                    duration_us: 40_000,
                    color: YuvColor::default(),
                }
            })
            .collect()
    }

    fn encode_stream(
        frames: &[Yuv420Frame],
        mode: VideoEncodeMode,
    ) -> Result<(EncodedVideoStream, u64, usize), PipelineError> {
        let mut encoder = CpuVideoStreamEncoder::with_default_memory_cap(
            Path::new("streaming-encoder-test"),
            mode,
            0,
            25,
            1,
            0,
        );
        for frame in frames {
            encoder.push_frame(frame.as_ref())?;
        }
        let peak_bytes = encoder.peak_pool_bytes();
        let peak_frames = encoder.peak_pool_frames();
        let stream = encoder.finish()?;
        Ok((stream, peak_bytes, peak_frames))
    }

    fn psnr(reference: &[u8], actual: &[u8]) -> f64 {
        let mut squared_error = 0_f64;
        for (left, right) in reference.iter().zip(actual) {
            let delta = f64::from(left.abs_diff(*right));
            squared_error += delta * delta;
        }
        let sample_count = u32::try_from(reference.len().max(1)).unwrap_or(u32::MAX);
        let mse = squared_error / f64::from(sample_count);
        if mse == 0.0 {
            f64::INFINITY
        } else {
            10.0 * (255.0_f64 * 255.0 / mse).log10()
        }
    }

    #[test]
    fn streaming_encoder_handles_hundreds_of_frames_for_every_cpu_codec()
    -> Result<(), PipelineError> {
        let modes = [
            VideoEncodeMode::CpuH264 {
                rate_control: VideoRateControl::Quality(VideoQuality::DEFAULT),
            },
            VideoEncodeMode::CpuH264 {
                rate_control: VideoRateControl::Bitrate(
                    fastconv_domain::VideoBitrate::new(200_000)
                        .map_err(|err| encode_error(Path::new("bitrate"), err.to_string()))?,
                ),
            },
            VideoEncodeMode::CpuVp9 {
                rate_control: VideoRateControl::DEFAULT,
            },
            VideoEncodeMode::CpuMjpeg {
                quality: VideoQuality::DEFAULT,
            },
            VideoEncodeMode::CpuAv1 {
                rate_control: VideoRateControl::DEFAULT,
            },
        ];
        let frames = smooth_frames(64, 48, 260);
        for mode in modes {
            // Parallel H.264 Quality admits two full GOPs, so its ring may hold
            // far more than eight tiny frames; serial codecs stay at 1..=8.
            let parallel = matches!(
                mode,
                VideoEncodeMode::CpuH264 {
                    rate_control: VideoRateControl::Quality(_)
                }
            );
            let (stream, peak_bytes, peak_frames) = encode_stream(&frames, mode)?;
            assert_eq!(stream.packets.len(), frames.len());
            let decoded = decode_video_track(
                Path::new("streaming-encoder-test"),
                &stream.track,
                &stream.packets,
            )?;
            assert_eq!(decoded.len(), frames.len());
            assert!(
                peak_bytes <= STREAMING_VIDEO_MEMORY_CAP_BYTES,
                "pool exceeded the byte cap: {peak_bytes} bytes"
            );
            if parallel {
                assert!(
                    peak_frames >= 1,
                    "parallel H.264 must admit at least one frame"
                );
            } else {
                assert!(
                    (1..=8).contains(&peak_frames),
                    "serial pool: {peak_frames} frames"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn streaming_encoder_bounded_pool_proves_raw_frames_would_exceed_cap()
    -> Result<(), PipelineError> {
        let frames = smooth_frames(640, 480, 600);
        let raw_total = u64::try_from(frames.len())
            .unwrap_or(u64::MAX)
            .saturating_mul(frames[0].y.len() as u64)
            .saturating_mul(3_u64)
            / 2_u64;
        assert!(raw_total > STREAMING_VIDEO_MEMORY_CAP_BYTES);
        let (stream, peak_bytes, peak_frames) = encode_stream(
            &frames,
            VideoEncodeMode::CpuMjpeg {
                quality: VideoQuality::DEFAULT,
            },
        )?;
        assert_eq!(stream.packets.len(), frames.len());
        assert!(peak_bytes <= STREAMING_VIDEO_MEMORY_CAP_BYTES);
        assert!(peak_frames <= 8);
        let raw_per_frame = (frames[0].y.len() * 3 / 2) as u64;
        assert_eq!(peak_bytes, raw_per_frame.saturating_mul(peak_frames as u64));
        Ok(())
    }

    #[test]
    fn streaming_encoder_quality_mode_retains_psnr() -> Result<(), PipelineError> {
        let frames = smooth_frames(96, 72, 60);
        let (stream, _, _) = encode_stream(
            &frames,
            VideoEncodeMode::CpuH264 {
                rate_control: VideoRateControl::Quality(
                    VideoQuality::new(95)
                        .map_err(|err| encode_error(Path::new("psnr"), err.to_string()))?,
                ),
            },
        )?;
        let decoded = decode_video_track(Path::new("psnr"), &stream.track, &stream.packets)?;
        assert_eq!(decoded.len(), frames.len());
        let mut lowest = f64::INFINITY;
        for (source, output) in frames.iter().zip(&decoded) {
            assert_eq!((output.width, output.height), (96, 72));
            lowest = lowest.min(psnr(&source.y, &output.y));
        }
        assert!(lowest > 32.0, "PSNR {lowest:.2} is too low");
        Ok(())
    }

    #[test]
    fn streaming_encoder_rejects_tight_budget_before_allocation() {
        let frames = smooth_frames(64, 48, 2);
        let mut encoder = CpuVideoStreamEncoder::new(
            Path::new("tight-budget"),
            VideoEncodeMode::CpuH264 {
                rate_control: VideoRateControl::DEFAULT,
            },
            0,
            25,
            1,
            0,
            1024,
        );
        assert!(matches!(
            encoder.push_frame(frames[0].as_ref()),
            Err(PipelineError::DecodeFailed { ref reason, .. })
                if reason.contains("per-track budget")
        ));
        assert_eq!(encoder.peak_pool_bytes(), 0);
    }

    #[test]
    fn streaming_encoder_rejects_dimension_change_and_empty_stream() {
        let frames = smooth_frames(64, 48, 1);
        let mut resized = smooth_frames(66, 48, 1);
        resized[0].pts_us = 40_000;
        let mut encoder = CpuVideoStreamEncoder::with_default_memory_cap(
            Path::new("dimension-change"),
            VideoEncodeMode::CpuH264 {
                rate_control: VideoRateControl::DEFAULT,
            },
            0,
            25,
            1,
            0,
        );
        assert!(encoder.push_frame(frames[0].as_ref()).is_ok());
        assert!(matches!(
            encoder.push_frame(resized[0].as_ref()),
            Err(PipelineError::EncodeFailed { ref reason, .. })
                if reason.contains("dimensions change mid-stream")
        ));
        // The failure is sticky: a later push must not start new workers.
        assert!(encoder.push_frame(frames[0].as_ref()).is_err());

        let empty = CpuVideoStreamEncoder::with_default_memory_cap(
            Path::new("empty-stream"),
            VideoEncodeMode::CpuH264 {
                rate_control: VideoRateControl::DEFAULT,
            },
            0,
            25,
            1,
            0,
        );
        assert!(matches!(
            empty.finish(),
            Err(PipelineError::EncodeFailed { ref reason, .. })
                if reason.contains("no video frames to encode")
        ));
    }

    #[test]
    fn streaming_encoder_drop_after_mid_stream_error_never_hangs() -> Result<(), PipelineError> {
        let (tx, rx) = mpsc::channel::<Result<(), PipelineError>>();
        thread::spawn(move || {
            let outcome = (|| -> Result<(), PipelineError> {
                let frames = smooth_frames(64, 48, 8);
                let mut encoder = CpuVideoStreamEncoder::with_default_memory_cap(
                    Path::new("drop-abort"),
                    VideoEncodeMode::CpuH264 {
                        rate_control: VideoRateControl::DEFAULT,
                    },
                    0,
                    25,
                    1,
                    0,
                );
                for frame in &frames {
                    encoder.push_frame(frame.as_ref())?;
                }
                // Actually exercise the mid-stream failure path: a dimension
                // change must be reported before the encoder is torn down.
                let mut resized = smooth_frames(66, 48, 1);
                resized[0].pts_us = 8 * 20_000;
                if !matches!(
                    encoder.push_frame(resized[0].as_ref()),
                    Err(PipelineError::EncodeFailed { ref reason, .. })
                        if reason.contains("dimensions change mid-stream")
                ) {
                    return Err(PipelineError::DecodeFailed {
                        path: PathBuf::from("drop-abort"),
                        reason: "dimension-change error was not reported".to_owned(),
                    });
                }
                // Drop without `finish`: workers must be aborted and joined.
                drop(encoder);
                Ok(())
            })();
            let _ = tx.send(outcome);
        });
        match rx.recv_timeout(std::time::Duration::from_secs(20)) {
            Ok(outcome) => outcome,
            Err(_) => Err(PipelineError::DecodeFailed {
                path: PathBuf::from("drop-abort"),
                reason: "teardown test worker timed out".to_owned(),
            }),
        }
    }

    #[test]
    fn frame_pool_recycles_without_growing_after_warmup() -> Result<(), PipelineError> {
        use crate::video_codecs::video_streaming_enc::Yuv420FramePool;
        let geometry = super::video_streaming_enc::test_geometry(Path::new("pool"), 64, 48)?;
        let pool = Yuv420FramePool::new(Path::new("pool"), geometry, 3)?;
        for _ in 0..100 {
            let frame = pool.acquire()?;
            assert!(frame.frame().is_some());
            drop(frame);
        }
        assert_eq!(pool.peak_allocated_frames(), 1);
        assert_eq!(
            pool.peak_allocated_bytes(),
            u64::try_from(geometry.y_len + 2 * geometry.chroma_len).unwrap_or(u64::MAX)
        );
        Ok(())
    }
}
