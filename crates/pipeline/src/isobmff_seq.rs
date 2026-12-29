//! Shared ISO/IEC 23008-12 image-sequence muxer for animated AVIF (`avis`)
//! and animated HEIC (`msf1`/`hevc`).
//!
//! Both codecs store their animation samples as a picture track in `moov`
//! and expose frame 0 as the primary still item through `meta`/`iloc`. The
//! primary item deliberately shares the exact bytes of sample 0 in `mdat`, so
//! still-image viewers show the first frame without a second compressed copy.
//! Everything here is safe Rust with checked arithmetic on every file offset.
//!
//! Box `FourCC`s are four-byte arrays threaded through many nested writers;
//! taking them by reference keeps the box-building helpers uniform at every
//! level of the container tree.
#![allow(
    clippy::trivially_copy_pass_by_ref,
    clippy::similar_names,
    reason = "ISO FourCCs and the standard stts/stsz/stsc/stss table abbreviations are domain names"
)]

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use fastconv_domain::AnimationLoop;

use crate::PipelineError;
use crate::video_anim::ANIM_MEMORY_LIMIT;

/// NAL length-prefix width used by both the HEVC samples and its `hvcC`.
const NAL_LENGTH_SIZE: u8 = 4;
const ALPHA_URN: &[u8] = b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha\0";
/// Largest `mdat` header written by `mdat_header` (extended-size form).
const MAX_MDAT_HEADER_LEN: usize = 16;

/// One coded animation sample. `data` is a raw AV1 OBU stream for AVIF, or a
/// sequence of 4-byte-length-prefixed HEVC NAL units for HEIC.
#[derive(Debug, Clone)]
pub(crate) struct SeqSample {
    pub(crate) data: Vec<u8>,
    pub(crate) duration_ms: u32,
    pub(crate) keyframe: bool,
}

/// HEVC decoder configuration, kept codec-neutral so this module does not need
/// to depend on a particular `heifer` box type.
#[derive(Debug, Clone)]
pub(crate) struct HevcConfigData {
    pub(crate) profile_idc: u8,
    pub(crate) level_idc: u8,
    pub(crate) chroma_format: u8,
    pub(crate) bit_depth_luma: u8,
    pub(crate) bit_depth_chroma: u8,
    pub(crate) nal_units: Vec<Vec<u8>>,
}

/// The codec-specific sample entry payload shared by `meta` and `stsd`.
#[derive(Debug, Clone)]
pub(crate) enum SeqCodecConfig {
    /// The four-byte `av1C` payload produced by `fc-av1-enc`'s
    /// `Context::container_sequence_header()`.
    Avif(Vec<u8>),
    Heic(HevcConfigData),
}

impl SeqCodecConfig {
    fn fourcc(&self) -> &'static [u8; 4] {
        match self {
            Self::Avif(_) => b"av01",
            Self::Heic(_) => b"hvc1",
        }
    }

    /// A monochrome variant for the auxiliary alpha track.
    fn alpha_variant(&self) -> Self {
        match self {
            Self::Avif(header) => {
                let mut alpha = header.clone();
                if alpha.len() >= 3 {
                    alpha[2] |= 0b0001_0000; // monochrome
                    alpha[2] &= !0b0000_1100; // no chroma subsampling
                }
                Self::Avif(alpha)
            }
            Self::Heic(config) => {
                let mut alpha = config.clone();
                alpha.chroma_format = 0;
                Self::Heic(alpha)
            }
        }
    }

    fn config_bytes(&self) -> Vec<u8> {
        match self {
            Self::Avif(header) => header.clone(),
            Self::Heic(config) => hevc_config_bytes(config),
        }
    }

    fn config_box(&self) -> Vec<u8> {
        let kind = match self {
            Self::Avif(_) => *b"av1C",
            Self::Heic(_) => *b"hvcC",
        };
        box_bytes(&kind, &self.config_bytes())
    }
}

/// A complete animated image sequence to mux.
pub(crate) struct ImageSequence<'a> {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) codec: &'a SeqCodecConfig,
    /// Codec configuration of the auxiliary alpha track. When present it must
    /// carry the alpha encoder's own parameter sets (not just a monochrome
    /// variant of the colour configuration).
    pub(crate) alpha_codec: Option<SeqCodecConfig>,
    pub(crate) color: &'a [SeqSample],
    pub(crate) alpha: &'a [SeqSample],
    pub(crate) loop_count: AnimationLoop,
}

fn push_u16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_be_bytes());
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_be_bytes());
}

fn push_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_be_bytes());
}

fn box_bytes(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let size = 8_usize.saturating_add(payload.len());
    let mut out = Vec::with_capacity(size);
    push_u32(&mut out, u32::try_from(size).unwrap_or(u32::MAX));
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    out
}

fn full_box(kind: &[u8; 4], version: u8, flags: u32, payload: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(payload.len().saturating_add(4));
    body.push(version);
    body.push(u8::try_from((flags >> 16) & 0xFF).unwrap_or(0));
    body.push(u8::try_from((flags >> 8) & 0xFF).unwrap_or(0));
    body.push(u8::try_from(flags & 0xFF).unwrap_or(0));
    body.extend_from_slice(payload);
    box_bytes(kind, &body)
}

fn hevc_config_bytes(config: &HevcConfigData) -> Vec<u8> {
    let mut out = Vec::new();
    out.push(1); // configurationVersion
    out.push(config.profile_idc & 0x1F);
    let compat = 1_u32 << (31 - u32::from(config.profile_idc.min(31)));
    out.extend_from_slice(&compat.to_be_bytes());
    out.extend_from_slice(&[0x90, 0, 0, 0, 0, 0]); // progressive, frame-only
    out.push(config.level_idc);
    out.extend_from_slice(&0xF000_u16.to_be_bytes()); // min_spatial_segmentation_idc
    out.push(0xFC); // parallelismType
    out.push(0xFC | (config.chroma_format & 0x03));
    out.push(0xF8 | (config.bit_depth_luma.saturating_sub(8) & 0x07));
    out.push(0xF8 | (config.bit_depth_chroma.saturating_sub(8) & 0x07));
    out.extend_from_slice(&[0, 0]); // avgFrameRate
    out.push((1 << 3) | (1 << 2) | (NAL_LENGTH_SIZE - 1));
    // One array per NAL unit type, in first-appearance order.
    let mut types: Vec<u8> = Vec::new();
    for nal in &config.nal_units {
        let kind = nal.first().map_or(0, |header| (header >> 1) & 0x3F);
        if !types.contains(&kind) {
            types.push(kind);
        }
    }
    out.push(u8::try_from(types.len()).unwrap_or(u8::MAX));
    for kind in types {
        let nals: Vec<&Vec<u8>> = config
            .nal_units
            .iter()
            .filter(|nal| nal.first().map_or(0, |header| (header >> 1) & 0x3F) == kind)
            .collect();
        out.push(0x80 | kind);
        push_u16(&mut out, u16::try_from(nals.len()).unwrap_or(u16::MAX));
        for nal in nals {
            push_u16(&mut out, u16::try_from(nal.len()).unwrap_or(u16::MAX));
            out.extend_from_slice(nal);
        }
    }
    out
}

fn ftyp_box(codec: &SeqCodecConfig) -> Vec<u8> {
    let (major, compatible): (&[u8; 4], &[&[u8; 4]]) = match codec {
        SeqCodecConfig::Avif(_) => (
            b"avis",
            &[b"avif", b"avis", b"mif1", b"msf1", b"miaf", b"MA1B"],
        ),
        SeqCodecConfig::Heic(_) => (b"heic", &[b"mif1", b"heic", b"msf1", b"hevc"]),
    };
    let mut body = Vec::with_capacity(8 + 4 * compatible.len());
    body.extend_from_slice(major);
    body.extend_from_slice(&0_u32.to_be_bytes());
    for brand in compatible {
        body.extend_from_slice(*brand);
    }
    box_bytes(b"ftyp", &body)
}

fn hdlr_box(handler: &[u8; 4]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&0_u32.to_be_bytes()); // pre_defined
    body.extend_from_slice(handler);
    body.extend_from_slice(&[0_u8; 12]); // reserved
    body.push(0); // empty name
    full_box(b"hdlr", 0, 0, &body)
}

fn ispe_box(width: u32, height: u32) -> Vec<u8> {
    let mut body = Vec::with_capacity(8);
    push_u32(&mut body, width);
    push_u32(&mut body, height);
    full_box(b"ispe", 0, 0, &body)
}

/// Coded picture size stored in `ispe` and in the track's `stsd` sample entry.
/// rav1e refuses pictures smaller than 16x16, so AVIF encodes even dimensions
/// rounded up to a multiple of 16; HEVC only needs even dimensions. This
/// mirrors the encoder padding in `avif_anim.rs`/`heic_anim.rs`, while `clap`
/// carries the visible crop. The AV1 ISOBMFF binding requires the `av01`
/// sample entry to match the Sequence Header's max frame dimensions.
fn coded_dimensions(seq: &ImageSequence<'_>) -> Option<(u32, u32)> {
    let pad = |value: u32| -> Option<u32> {
        let even = crate::video_anim::even_dim(value)?;
        match seq.codec {
            SeqCodecConfig::Avif(_) => even.checked_add(15).map(|value| value & !15),
            SeqCodecConfig::Heic(_) => Some(even),
        }
    };
    Some((pad(seq.width)?, pad(seq.height)?))
}

/// ISO/IEC 14496-12 `clap`: the visible window centred inside the coded
/// picture. Offsets are expressed in halves of a pixel so odd crops are exact.
fn clap_box(coded_width: u32, coded_height: u32, width: u32, height: u32) -> Option<Vec<u8>> {
    let offset = |visible: u32, coded: u32| -> Option<i32> {
        i32::try_from(visible)
            .ok()?
            .checked_sub(i32::try_from(coded).ok()?)
    };
    let horiz = offset(width, coded_width)?;
    let vert = offset(height, coded_height)?;
    let mut body = Vec::with_capacity(32);
    for value in [width, 1_u32, height, 1_u32] {
        push_u32(&mut body, value);
    }
    body.extend_from_slice(&horiz.to_be_bytes());
    push_u32(&mut body, 2);
    body.extend_from_slice(&vert.to_be_bytes());
    push_u32(&mut body, 2);
    // `clap` is a plain box, unlike the ispe/pixi FullBoxes around it.
    Some(box_bytes(b"clap", &body))
}

fn pixi_box(channels: u8) -> Vec<u8> {
    let mut body = vec![8_u8; 1 + usize::from(channels)];
    body[0] = channels;
    full_box(b"pixi", 0, 0, &body)
}

fn colr_box() -> Vec<u8> {
    let mut body = Vec::with_capacity(11);
    body.extend_from_slice(b"nclx");
    push_u16(&mut body, 1); // BT.709 primaries
    push_u16(&mut body, 13); // sRGB transfer
    push_u16(&mut body, 6); // BT.601 matrix
    body.push(0x80); // full range
    // `colr` is a plain box (not a FullBox) despite carrying coded values.
    box_bytes(b"colr", &body)
}

fn auxc_box() -> Vec<u8> {
    full_box(b"auxC", 0, 0, ALPHA_URN)
}

fn iinf_box(has_alpha: bool, codec: &SeqCodecConfig) -> Vec<u8> {
    let mut body = Vec::new();
    push_u16(&mut body, if has_alpha { 2 } else { 1 });
    for (id, item_type) in [(1_u16, codec.fourcc()), (2_u16, codec.fourcc())] {
        if id == 2 && !has_alpha {
            continue;
        }
        let mut entry = Vec::new();
        push_u16(&mut entry, id);
        push_u16(&mut entry, 0); // protection index
        entry.extend_from_slice(item_type);
        entry.push(0); // null-terminated item name (empty)
        // ISO/IEC 23008-12 §6.4.2: item 2 is the auxiliary alpha item and
        // must be hidden so still decoders present only the primary item.
        body.extend_from_slice(&full_box(
            b"infe",
            2,
            u32::from(id == 2 && has_alpha),
            &entry,
        ));
    }
    full_box(b"iinf", 0, 0, &body)
}

fn ipma_box(has_alpha: bool) -> Vec<u8> {
    let mut body = Vec::new();
    push_u32(&mut body, if has_alpha { 2 } else { 1 });
    // Item 1: ispe, pixi, colr, codec config, clap (all essential). MIAF
    // requires clap to be essential, otherwise decoders ignore the crop.
    let mut item = Vec::new();
    push_u16(&mut item, 1);
    item.push(5);
    for index in 1_u8..=5 {
        item.push(0x80 | index);
    }
    body.extend_from_slice(&item);
    if has_alpha {
        // Item 2: auxC, ispe, pixi, monochrome codec config, then the shared
        // clap property kept last so it is applied after the other properties.
        let mut item = Vec::new();
        push_u16(&mut item, 2);
        item.push(5);
        for index in [6_u8, 7, 8, 9, 5] {
            item.push(0x80 | index);
        }
        body.extend_from_slice(&item);
    }
    full_box(b"ipma", 0, 0, &body)
}

fn iprp_box(seq: &ImageSequence<'_>) -> Option<Vec<u8>> {
    let (coded_width, coded_height) = coded_dimensions(seq)?;
    let clap = clap_box(coded_width, coded_height, seq.width, seq.height)?;
    let mut props = Vec::new();
    // ispe describes the coded picture; clap carries the visible crop.
    props.extend_from_slice(&ispe_box(coded_width, coded_height));
    props.extend_from_slice(&pixi_box(3));
    props.extend_from_slice(&colr_box());
    props.extend_from_slice(&seq.codec.config_box());
    props.extend_from_slice(&clap);
    if !seq.alpha.is_empty() {
        props.extend_from_slice(&auxc_box());
        props.extend_from_slice(&ispe_box(coded_width, coded_height));
        props.extend_from_slice(&pixi_box(1));
        props.extend_from_slice(&seq.alpha_codec.as_ref().map_or_else(
            || seq.codec.alpha_variant().config_box(),
            SeqCodecConfig::config_box,
        ));
    }
    let ipco = box_bytes(b"ipco", &props);
    let mut body = Vec::with_capacity(ipco.len().saturating_add(64));
    body.extend_from_slice(&ipco);
    body.extend_from_slice(&ipma_box(!seq.alpha.is_empty()));
    Some(box_bytes(b"iprp", &body))
}

fn iref_box() -> Vec<u8> {
    let mut entry = Vec::new();
    push_u16(&mut entry, 2); // from item 2 (alpha)
    push_u16(&mut entry, 1); // one reference
    push_u16(&mut entry, 1); // to item 1 (color)
    let mut body = Vec::new();
    // `iref` children are plain boxes (no version/flags).
    body.extend_from_slice(&box_bytes(b"auxl", &entry));
    full_box(b"iref", 0, 0, &body)
}

fn iloc_box(
    has_alpha: bool,
    wide_offsets: bool,
    color_offset: u64,
    color_len: usize,
    alpha_offset: u64,
    alpha_len: usize,
) -> Vec<u8> {
    let offset_size = if wide_offsets { 8_u8 } else { 4 };
    let length_size = 4_u8;
    let mut body = Vec::new();
    body.push((offset_size << 4) | length_size);
    body.push(0); // base_offset_size = 0, index_size = 0
    push_u16(&mut body, if has_alpha { 2 } else { 1 });
    for (id, offset, len) in [
        (1_u16, color_offset, color_len),
        (2_u16, alpha_offset, alpha_len),
    ] {
        if id == 2 && !has_alpha {
            continue;
        }
        push_u16(&mut body, id);
        push_u16(&mut body, 0); // data_reference_index
        push_u16(&mut body, 1); // extent_count
        if wide_offsets {
            push_u64(&mut body, offset);
        } else {
            push_u32(&mut body, u32::try_from(offset).unwrap_or(u32::MAX));
        }
        push_u32(&mut body, u32::try_from(len).unwrap_or(u32::MAX));
    }
    full_box(b"iloc", 0, 0, &body)
}

#[allow(
    clippy::too_many_arguments,
    reason = "offset layout, colour/alpha extents and box flags are one explicit meta-box assembly"
)]
fn meta_box(
    seq: &ImageSequence<'_>,
    wide_offsets: bool,
    color_offset: u64,
    color_len: usize,
    alpha_offset: u64,
    alpha_len: usize,
) -> Option<Vec<u8>> {
    let mut body = Vec::new();
    body.extend_from_slice(&hdlr_box(b"pict"));
    let mut pitm = Vec::new();
    push_u16(&mut pitm, 1);
    body.extend_from_slice(&full_box(b"pitm", 0, 0, &pitm));
    body.extend_from_slice(&iinf_box(!seq.alpha.is_empty(), seq.codec));
    body.extend_from_slice(&iprp_box(seq)?);
    if !seq.alpha.is_empty() {
        body.extend_from_slice(&iref_box());
    }
    body.extend_from_slice(&iloc_box(
        !seq.alpha.is_empty(),
        wide_offsets,
        color_offset,
        color_len,
        alpha_offset,
        alpha_len,
    ));
    Some(full_box(b"meta", 0, 0, &body))
}

fn fixed_matrix() -> [u8; 36] {
    let mut matrix = [0_u8; 36];
    for (chunk, value) in matrix.as_chunks_mut::<4>().0.iter_mut().zip([
        0x0001_0000_u32,
        0,
        0,
        0,
        0x0001_0000,
        0,
        0,
        0,
        0x4000_0000,
    ]) {
        *chunk = value.to_be_bytes();
    }
    matrix
}

fn mvhd_box(duration: u64, wide: bool, next_track_id: u32) -> Vec<u8> {
    let mut body = Vec::new();
    if wide {
        body.extend_from_slice(&0_u64.to_be_bytes());
        body.extend_from_slice(&0_u64.to_be_bytes());
        push_u32(&mut body, 1000);
        push_u64(&mut body, duration);
    } else {
        push_u32(&mut body, 0);
        push_u32(&mut body, 0);
        push_u32(&mut body, 1000);
        push_u32(&mut body, u32::try_from(duration).unwrap_or(u32::MAX));
    }
    body.extend_from_slice(&0x0001_0000_u32.to_be_bytes()); // rate
    push_u16(&mut body, 0x0100); // volume
    push_u16(&mut body, 0); // reserved
    body.extend_from_slice(&[0_u8; 8]); // reserved
    body.extend_from_slice(&fixed_matrix());
    body.extend_from_slice(&[0_u8; 24]); // pre_defined
    push_u32(&mut body, next_track_id);
    full_box(b"mvhd", u8::from(wide), 0, &body)
}

fn tkhd_box(
    track_id: u32,
    duration: u64,
    wide: bool,
    hidden: bool,
    width: u32,
    height: u32,
) -> Vec<u8> {
    let mut body = Vec::new();
    let flags = if hidden { 0 } else { 7 };
    if wide {
        body.extend_from_slice(&0_u64.to_be_bytes());
        body.extend_from_slice(&0_u64.to_be_bytes());
        push_u32(&mut body, track_id);
        body.extend_from_slice(&[0_u8; 4]); // reserved
        push_u64(&mut body, duration);
    } else {
        push_u32(&mut body, 0);
        push_u32(&mut body, 0);
        push_u32(&mut body, track_id);
        body.extend_from_slice(&[0_u8; 4]); // reserved
        push_u32(&mut body, u32::try_from(duration).unwrap_or(u32::MAX));
    }
    body.extend_from_slice(&[0_u8; 8]); // reserved
    push_u16(&mut body, 0); // layer
    push_u16(&mut body, 0); // alternate group
    push_u16(&mut body, 0); // volume (visual tracks)
    push_u16(&mut body, 0); // reserved
    body.extend_from_slice(&fixed_matrix());
    let w = width << 16;
    let h = height << 16;
    push_u32(&mut body, w);
    push_u32(&mut body, h);
    full_box(b"tkhd", u8::from(wide), flags, &body)
}

fn elst_box(loop_count: AnimationLoop, media_duration: u64, wide: bool) -> Vec<u8> {
    let repeats = loop_count != AnimationLoop::Times(std::num::NonZeroU16::MIN);
    let flags = u32::from(repeats);
    // libavif rejects a repeating edit list whose entry_count is not 1, so a
    // finite loop must use ONE repeating entry whose segment is one play. The
    // finite count lives in `tkhd`/`mvhd` (N * media_duration) and is recovered
    // by the test-only `read_loop_count`; other consumers may ignore that limit
    // and loop indefinitely with this libavif-compatible form.
    let mut body = Vec::new();
    push_u32(&mut body, 1);
    if wide {
        push_u64(&mut body, media_duration);
        push_u64(&mut body, 0); // media_time
    } else {
        push_u32(&mut body, u32::try_from(media_duration).unwrap_or(u32::MAX));
        push_u32(&mut body, 0); // media_time
    }
    push_u16(&mut body, 1); // media_rate_integer
    push_u16(&mut body, 0); // media_rate_fraction
    let edts = full_box(b"elst", u8::from(wide), flags, &body);
    box_bytes(b"edts", &edts)
}

fn mdhd_box(duration: u64, wide: bool) -> Vec<u8> {
    let mut body = Vec::new();
    if wide {
        body.extend_from_slice(&0_u64.to_be_bytes());
        body.extend_from_slice(&0_u64.to_be_bytes());
        push_u32(&mut body, 1000);
        push_u64(&mut body, duration);
    } else {
        push_u32(&mut body, 0);
        push_u32(&mut body, 0);
        push_u32(&mut body, 1000);
        push_u32(&mut body, u32::try_from(duration).unwrap_or(u32::MAX));
    }
    push_u16(&mut body, 0x55C4); // "und"
    push_u16(&mut body, 0); // pre_defined
    full_box(b"mdhd", u8::from(wide), 0, &body)
}

fn dinf_box() -> Vec<u8> {
    let url = full_box(b"url ", 0, 1, &[]);
    let mut dref = Vec::new();
    push_u32(&mut dref, 1);
    dref.extend_from_slice(&url);
    box_bytes(b"dinf", &full_box(b"dref", 0, 0, &dref))
}

fn visual_sample_entry(codec: &SeqCodecConfig, width: u32, height: u32, alpha: bool) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&[0_u8; 6]);
    push_u16(&mut body, 1); // data_reference_index
    push_u16(&mut body, 0); // pre_defined
    push_u16(&mut body, 0); // reserved
    body.extend_from_slice(&[0_u8; 12]); // pre_defined[3]
    push_u16(&mut body, u16::try_from(width).unwrap_or(u16::MAX));
    push_u16(&mut body, u16::try_from(height).unwrap_or(u16::MAX));
    body.extend_from_slice(&0x0048_0000_u32.to_be_bytes()); // horizresolution
    body.extend_from_slice(&0x0048_0000_u32.to_be_bytes()); // vertresolution
    body.extend_from_slice(&[0_u8; 4]); // reserved
    push_u16(&mut body, 1); // frame_count
    body.extend_from_slice(&[0_u8; 32]); // compressorname
    push_u16(&mut body, 0x0018); // depth
    body.push(0xFF); // pre_defined (-1)
    body.push(0xFF);
    body.extend_from_slice(&codec.config_box());
    if alpha {
        body.extend_from_slice(&full_box(b"auxi", 0, 0, ALPHA_URN));
    }
    if !alpha {
        body.extend_from_slice(&colr_box());
    }
    body
}

fn stsd_box(codec: &SeqCodecConfig, width: u32, height: u32, alpha: bool) -> Vec<u8> {
    let entry = box_bytes(
        codec.fourcc(),
        &visual_sample_entry(codec, width, height, alpha),
    );
    let mut body = Vec::new();
    push_u32(&mut body, 1);
    body.extend_from_slice(&entry);
    full_box(b"stsd", 0, 0, &body)
}

fn stbl_box(
    codec: &SeqCodecConfig,
    coded_width: u32,
    coded_height: u32,
    alpha: bool,
    samples: &[SeqSample],
    chunk_offset: u64,
    wide_offsets: bool,
) -> Vec<u8> {
    // Collapse consecutive equal frame durations into (count, delta) runs so
    // constant-FPS animations keep a one-entry `stts` table.
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for sample in samples {
        if let Some(last) = runs.last_mut()
            && last.1 == sample.duration_ms
        {
            last.0 = last.0.saturating_add(1);
        } else {
            runs.push((1, sample.duration_ms));
        }
    }
    let mut stts = Vec::new();
    push_u32(&mut stts, u32::try_from(runs.len()).unwrap_or(u32::MAX));
    for (count, delta) in runs {
        push_u32(&mut stts, count);
        push_u32(&mut stts, delta);
    }
    let mut stsz = Vec::new();
    push_u32(&mut stsz, 0); // sample_size: variable
    push_u32(&mut stsz, u32::try_from(samples.len()).unwrap_or(u32::MAX));
    for sample in samples {
        push_u32(
            &mut stsz,
            u32::try_from(sample.data.len()).unwrap_or(u32::MAX),
        );
    }
    let mut stsc = Vec::new();
    push_u32(&mut stsc, 1); // entry_count
    push_u32(&mut stsc, 1); // first_chunk
    push_u32(&mut stsc, u32::try_from(samples.len()).unwrap_or(u32::MAX));
    push_u32(&mut stsc, 1); // sample_description_index
    let mut offsets = Vec::new();
    push_u32(&mut offsets, 1); // entry_count
    if wide_offsets {
        push_u64(&mut offsets, chunk_offset);
    } else {
        push_u32(
            &mut offsets,
            u32::try_from(chunk_offset).unwrap_or(u32::MAX),
        );
    }
    let mut body = Vec::new();
    body.extend_from_slice(&stsd_box(codec, coded_width, coded_height, alpha));
    body.extend_from_slice(&full_box(b"stts", 0, 0, &stts));
    body.extend_from_slice(&full_box(b"stsz", 0, 0, &stsz));
    body.extend_from_slice(&full_box(b"stsc", 0, 0, &stsc));
    body.extend_from_slice(&full_box(
        if wide_offsets { b"co64" } else { b"stco" },
        0,
        0,
        &offsets,
    ));
    if samples.iter().any(|sample| sample.keyframe) {
        let mut stss = Vec::new();
        let count = samples.iter().filter(|sample| sample.keyframe).count();
        push_u32(&mut stss, u32::try_from(count).unwrap_or(u32::MAX));
        for (index, sample) in samples.iter().enumerate() {
            if sample.keyframe {
                push_u32(
                    &mut stss,
                    u32::try_from(index.saturating_add(1)).unwrap_or(u32::MAX),
                );
            }
        }
        body.extend_from_slice(&full_box(b"stss", 0, 0, &stss));
    }
    box_bytes(b"stbl", &body)
}

#[allow(
    clippy::too_many_arguments,
    reason = "one track descriptor carries display and coded geometry plus header, edit, media and sample-table facts"
)]
fn trak_box(
    track_id: u32,
    handler: &[u8; 4],
    hidden: bool,
    codec: &SeqCodecConfig,
    width: u32,
    height: u32,
    coded_width: u32,
    coded_height: u32,
    duration: u64,
    loop_count: AnimationLoop,
    media_duration: u64,
    samples: &[SeqSample],
    chunk_offset: u64,
    wide: bool,
    wide_offsets: bool,
) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&tkhd_box(track_id, duration, wide, hidden, width, height));
    if hidden {
        // `tref` children are plain boxes carrying 32-bit track IDs only.
        let mut tref = Vec::new();
        tref.extend_from_slice(&box_bytes(b"auxl", &1_u32.to_be_bytes()));
        body.extend_from_slice(&box_bytes(b"tref", &tref));
    }
    body.extend_from_slice(&elst_box(loop_count, media_duration, wide));
    let mut minf = Vec::new();
    minf.extend_from_slice(&full_box(b"vmhd", 0, 1, &[0_u8; 8]));
    minf.extend_from_slice(&dinf_box());
    minf.extend_from_slice(&stbl_box(
        codec,
        coded_width,
        coded_height,
        hidden,
        samples,
        chunk_offset,
        wide_offsets,
    ));
    let mut mdia = Vec::new();
    mdia.extend_from_slice(&mdhd_box(media_duration, wide));
    mdia.extend_from_slice(&hdlr_box(handler));
    mdia.extend_from_slice(&box_bytes(b"minf", &minf));
    body.extend_from_slice(&box_bytes(b"mdia", &mdia));
    box_bytes(b"trak", &body)
}

fn moov_box(
    seq: &ImageSequence<'_>,
    media_duration: u64,
    track_duration: u64,
    wide: bool,
    wide_offsets: bool,
    color_offset: u64,
    alpha_offset: u64,
) -> Option<Vec<u8>> {
    // `stsd` describes the coded frames, not the visible crop carried by
    // `clap`. AV1 requires the sample entry to match the Sequence Header.
    let (coded_width, coded_height) = coded_dimensions(seq)?;
    let mut body = Vec::new();
    let next_track_id = if seq.alpha.is_empty() { 2 } else { 3 };
    let mvhd_duration = match seq.loop_count {
        AnimationLoop::Infinite => {
            if wide {
                u64::MAX
            } else {
                u64::from(u32::MAX)
            }
        }
        AnimationLoop::Times(_) => track_duration,
    };
    body.extend_from_slice(&mvhd_box(mvhd_duration, wide, next_track_id));
    body.extend_from_slice(&trak_box(
        1,
        b"pict",
        false,
        seq.codec,
        seq.width,
        seq.height,
        coded_width,
        coded_height,
        track_duration,
        seq.loop_count,
        media_duration,
        seq.color,
        color_offset,
        wide,
        wide_offsets,
    ));
    if !seq.alpha.is_empty() {
        let alpha_codec = seq
            .alpha_codec
            .clone()
            .unwrap_or_else(|| seq.codec.alpha_variant());
        body.extend_from_slice(&trak_box(
            2,
            b"auxv",
            true,
            &alpha_codec,
            seq.width,
            seq.height,
            coded_width,
            coded_height,
            track_duration,
            seq.loop_count,
            media_duration,
            seq.alpha,
            alpha_offset,
            wide,
            wide_offsets,
        ));
    }
    Some(box_bytes(b"moov", &body))
}

fn mdat_header(payload_len: usize) -> Vec<u8> {
    let mut header = Vec::with_capacity(16);
    if payload_len.saturating_add(8) <= usize::try_from(u32::MAX).unwrap_or(usize::MAX) {
        push_u32(
            &mut header,
            u32::try_from(payload_len.saturating_add(8)).unwrap_or(u32::MAX),
        );
        header.extend_from_slice(b"mdat");
    } else {
        push_u32(&mut header, 1);
        header.extend_from_slice(b"mdat");
        push_u64(
            &mut header,
            u64::try_from(payload_len.saturating_add(16)).unwrap_or(u64::MAX),
        );
    }
    header
}

fn track_duration(loop_count: AnimationLoop, media_duration: u64) -> Result<u64, PipelineError> {
    match loop_count {
        AnimationLoop::Infinite => Ok(if media_duration > u64::from(u32::MAX) {
            // A version-1 `tkhd`/`mvhd` carries an unknown/infinite duration
            // as all ones; version 0 stays at the 32-bit maximum.
            u64::MAX
        } else {
            u64::from(u32::MAX)
        }),
        AnimationLoop::Times(times) => media_duration
            .checked_mul(u64::from(times.get()))
            .ok_or_else(|| PipelineError::EncodeFailed {
                path: Path::new("isobmff-sequence").to_path_buf(),
                reason: "animation track duration overflows".to_owned(),
            }),
    }
}

/// Reads the loop indicator that both the probe and the muxer agree on:
/// an edit list with the repeat flag set means infinite playback unless the
/// track duration is finite (then it is `duration / segment_duration` plays).
#[cfg(test)]
pub(crate) fn read_loop_count(bytes: &[u8]) -> AnimationLoop {
    let Some(moov) = child_box(bytes, b"moov") else {
        return AnimationLoop::Times(std::num::NonZeroU16::MIN);
    };
    for (_, trak) in child_boxes(moov).filter(|(kind, _)| kind == b"trak") {
        let Some((tkhd_version, _, tkhd)) = parse_full_box(b"tkhd", trak) else {
            continue;
        };
        let duration = if tkhd_version == 1 {
            // Version 1 payload: creation(8) + modification(8) + track_ID(4)
            // + reserved(4) + duration(8).
            tkhd.get(24..32)
                .and_then(|raw| <[u8; 8]>::try_from(raw).ok())
                .map(u64::from_be_bytes)
        } else {
            tkhd.get(16..20)
                .and_then(|raw| <[u8; 4]>::try_from(raw).ok())
                .map(|raw| u64::from(u32::from_be_bytes(raw)))
        };
        let Some(elst) = child_box(trak, b"edts").and_then(|edts| child_box(edts, b"elst")) else {
            continue;
        };
        let version = *elst.first().unwrap_or(&0);
        let flags = u32::from_be_bytes([
            0,
            *elst.get(1).unwrap_or(&0),
            *elst.get(2).unwrap_or(&0),
            *elst.get(3).unwrap_or(&0),
        ]);
        let segment = if version == 1 {
            elst.get(8..16)
                .and_then(|raw| <[u8; 8]>::try_from(raw).ok())
                .map(u64::from_be_bytes)
        } else {
            elst.get(8..12)
                .and_then(|raw| <[u8; 4]>::try_from(raw).ok())
                .map(|raw| u64::from(u32::from_be_bytes(raw)))
        };
        if flags & 1 == 0 {
            return AnimationLoop::Times(std::num::NonZeroU16::MIN);
        }
        let indefinite = duration
            .is_none_or(|value| value == 0 || value == u64::from(u32::MAX) || value == u64::MAX)
            || segment.is_none_or(|value| value == 0);
        if indefinite {
            return AnimationLoop::Infinite;
        }
        // Finite track duration: the edit segment is played `duration / segment` times.
        let plays = duration.unwrap_or(1) / segment.unwrap_or(1);
        let plays = plays.clamp(1, u64::from(u16::MAX));
        let plays = u16::try_from(plays).unwrap_or(u16::MAX).max(1);
        return AnimationLoop::Times(
            std::num::NonZeroU16::new(plays).unwrap_or(std::num::NonZeroU16::MIN),
        );
    }
    AnimationLoop::Times(std::num::NonZeroU16::MIN)
}

#[cfg(any(test, feature = "img-avif-dec", feature = "img-heic-dec"))]
fn child_boxes(bytes: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    let mut pos = 0_usize;
    std::iter::from_fn(move || {
        if pos.saturating_add(8) > bytes.len() {
            return None;
        }
        let size = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]);
        let kind = [
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ];
        let (header, len) = if size == 1 {
            let extended = bytes.get(pos + 8..pos + 16)?;
            let extended = u64::from_be_bytes(<[u8; 8]>::try_from(extended).ok()?);
            let total = usize::try_from(extended).ok()?;
            (16_usize, total.saturating_sub(16))
        } else if size == 0 {
            (8_usize, bytes.len().saturating_sub(pos).saturating_sub(8))
        } else {
            let total = usize::try_from(size).ok()?;
            (8_usize, total.saturating_sub(8))
        };
        let start = pos.checked_add(header)?;
        let end = start.checked_add(len)?;
        let content = bytes.get(start..end)?;
        pos = end;
        Some((kind, content))
    })
}

#[cfg(any(test, feature = "img-avif-dec", feature = "img-heic-dec"))]
fn child_box<'a>(bytes: &'a [u8], wanted: &[u8; 4]) -> Option<&'a [u8]> {
    child_boxes(bytes)
        .find(|(kind, _)| kind == wanted)
        .map(|(_, content)| content)
}

/// Rounds `numerator / denominator` half up and clamps it to `limit`. All
/// products are checked in u128 so arbitrary clap fractions stay bounded.
#[cfg(any(test, feature = "img-avif-dec", feature = "img-heic-dec"))]
fn rounded_ratio(numerator: u128, denominator: u128, limit: u32) -> Option<u32> {
    let rounded = numerator
        .checked_add(denominator / 2)?
        .checked_div(denominator)?;
    Some(u32::try_from(rounded).unwrap_or(limit).min(limit))
}

/// Top-left crop origin: `offset/offset_den + full/2 - kept/(2*kept_den)`
/// (the ISO centring formula simplified), rounded and clamped to the coded
/// dimension. Negative results become zero.
#[cfg(any(test, feature = "img-avif-dec", feature = "img-heic-dec"))]
fn clap_origin(
    offset_num: i32,
    offset_den: u32,
    full: u32,
    kept_num: u32,
    kept_den: u32,
) -> Option<u32> {
    let offset_den = u128::from(offset_den);
    let kept_den = u128::from(kept_den);
    // Common denominator 2 * offset_den * kept_den keeps every term integral.
    let common = offset_den.checked_mul(2)?.checked_mul(kept_den)?;
    let mut positive = u128::from(full)
        .checked_mul(offset_den)?
        .checked_mul(kept_den)?;
    let mut negative = u128::from(kept_num).checked_mul(offset_den)?;
    let magnitude = u128::from(offset_num.unsigned_abs())
        .checked_mul(2)?
        .checked_mul(kept_den)?;
    if offset_num >= 0 {
        positive = positive.checked_add(magnitude)?;
    } else {
        negative = negative.checked_add(magnitude)?;
    }
    if positive < negative {
        return Some(0);
    }
    rounded_ratio(positive - negative, common, full)
}

/// Applies an associated `clap` crop to coded dimensions. Integer rationals
/// reproduce heifer's `clean_aperture` and the probe's rounding exactly.
#[cfg(any(test, feature = "img-avif-dec", feature = "img-heic-dec"))]
fn clap_dimensions((width, height): (u32, u32), clap: &[u8]) -> Option<(u32, u32)> {
    // `clap` is a plain box: the first field is widthNum, not a FullBox header.
    let field = |at: usize| -> Option<u32> {
        Some(u32::from_be_bytes(
            <[u8; 4]>::try_from(clap.get(at..at.checked_add(4)?)?).ok()?,
        ))
    };
    let (width_num, width_den) = (field(0)?, field(4)?);
    let (height_num, height_den) = (field(8)?, field(12)?);
    let horiz_num = i32::from_be_bytes(<[u8; 4]>::try_from(clap.get(16..20)?).ok()?);
    let horiz_den = field(20)?;
    let vert_num = i32::from_be_bytes(<[u8; 4]>::try_from(clap.get(24..28)?).ok()?);
    let vert_den = field(28)?;
    if width_den == 0 || height_den == 0 || horiz_den == 0 || vert_den == 0 {
        return None;
    }
    let left = clap_origin(horiz_num, horiz_den, width, width_num, width_den)?;
    let top = clap_origin(vert_num, vert_den, height, height_num, height_den)?;
    let cropped_w = rounded_ratio(
        u128::from(width_num),
        u128::from(width_den),
        width.saturating_sub(left),
    )?;
    let cropped_h = rounded_ratio(
        u128::from(height_num),
        u128::from(height_den),
        height.saturating_sub(top),
    )?;
    (cropped_w > 0 && cropped_h > 0).then_some((cropped_w, cropped_h))
}

/// 1-based `ipco` indices associated with `item_id` in `meta/iprp/ipma`, both
/// essential and non-essential. Shared properties may appear on several items.
#[cfg(any(test, feature = "img-avif-dec", feature = "img-heic-dec"))]
fn primary_associations(iprp: &[u8], item_id: u32) -> Option<Vec<u16>> {
    let (version, flags, body) = parse_full_box(b"ipma", iprp)?;
    if version > 1 {
        return None;
    }
    let count = u32::from_be_bytes(<[u8; 4]>::try_from(body.get(0..4)?).ok()?);
    let entries = usize::try_from(count).ok()?;
    let id_len = if version == 0 { 2_usize } else { 4 };
    let assoc_len = if flags & 1 != 0 { 2_usize } else { 1 };
    if entries > body.len().saturating_sub(4) / id_len.saturating_add(1) {
        return None;
    }
    let mut pos = 4_usize;
    for _ in 0..entries {
        let raw_id = body.get(pos..pos.checked_add(id_len)?)?;
        let current = if version == 0 {
            u32::from(u16::from_be_bytes(<[u8; 2]>::try_from(raw_id).ok()?))
        } else {
            u32::from_be_bytes(<[u8; 4]>::try_from(raw_id).ok()?)
        };
        pos = pos.checked_add(id_len)?;
        let assoc_count = usize::from(*body.get(pos)?);
        pos = pos.checked_add(1)?;
        if current == item_id {
            if assoc_count > body.len().saturating_sub(pos) / assoc_len {
                return None;
            }
            let mut indices = Vec::with_capacity(assoc_count);
            for _ in 0..assoc_count {
                let raw = body.get(pos..pos.checked_add(assoc_len)?)?;
                let index = if assoc_len == 2 {
                    u16::from_be_bytes(<[u8; 2]>::try_from(raw).ok()?) & 0x7FFF
                } else {
                    u16::from(*raw.first()? & 0x7F)
                };
                pos = pos.checked_add(assoc_len)?;
                if index != 0 {
                    indices.push(index);
                }
            }
            return Some(indices);
        }
        pos = pos.checked_add(assoc_count.checked_mul(assoc_len)?)?;
    }
    None
}

/// Reads the primary image's *display* dimensions without decoding pixels.
/// `pitm` selects the primary item; its `ipma` associations select which `ispe`
/// (and `clap`) properties belong to it, so unrelated thumbnails cannot win.
#[cfg(any(test, feature = "img-avif-dec", feature = "img-heic-dec"))]
pub(crate) fn primary_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    primary_dimensions_inner(bytes, true)
}

/// Reads the primary image's uncropped *coded* dimensions from `ispe` (without
/// applying `clap`), for sizing decoder pixel caps against the actual bitstream.
#[cfg(any(test, feature = "img-avif-dec"))]
pub(crate) fn primary_coded_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    primary_dimensions_inner(bytes, false)
}

#[cfg(any(test, feature = "img-avif-dec", feature = "img-heic-dec"))]
fn primary_dimensions_inner(bytes: &[u8], apply_clap: bool) -> Option<(u32, u32)> {
    let meta = child_box(bytes, b"meta")?;
    let meta = meta.get(4..)?; // meta is a FullBox
    let (pitm_version, _, pitm) = parse_full_box(b"pitm", meta)?;
    // `pitm` is a FullBox: version 0 carries a 16-bit item_ID, version 1 a
    // 32-bit one. Truncating a version-1 ID would select the wrong item.
    let item_id = match pitm_version {
        0 => u32::from(u16::from_be_bytes(
            <[u8; 2]>::try_from(pitm.get(0..2)?).ok()?,
        )),
        1 => u32::from_be_bytes(<[u8; 4]>::try_from(pitm.get(0..4)?).ok()?),
        _ => return None,
    };
    let iprp = child_box(meta, b"iprp")?;
    let ipco = child_box(iprp, b"ipco")?;
    let properties: Vec<([u8; 4], &[u8])> = child_boxes(ipco).collect();
    let mut coded = None;
    let mut crops = Vec::new();
    for index in primary_associations(iprp, item_id)? {
        let Some(&(kind, payload)) = properties.get(usize::from(index).checked_sub(1)?) else {
            continue;
        };
        if kind == *b"ispe" && coded.is_none() {
            let width = u32::from_be_bytes(<[u8; 4]>::try_from(payload.get(4..8)?).ok()?);
            let height = u32::from_be_bytes(<[u8; 4]>::try_from(payload.get(8..12)?).ok()?);
            coded = Some((width, height));
        } else if apply_clap && kind == *b"clap" {
            crops.push(payload);
        }
    }
    let mut size = coded?;
    if apply_clap {
        for crop in crops {
            size = clap_dimensions(size, crop)?;
        }
    }
    (size.0 > 0 && size.1 > 0).then_some(size)
}

#[cfg(any(test, feature = "img-avif-dec", feature = "img-heic-dec"))]
fn parse_full_box<'a>(kind: &[u8; 4], parent: &'a [u8]) -> Option<(u8, u32, &'a [u8])> {
    let content = child_box(parent, kind)?;
    let version = *content.first()?;
    let flags = u32::from_be_bytes([0, *content.get(1)?, *content.get(2)?, *content.get(3)?]);
    Some((version, flags, content.get(4..)?))
}

/// Charges the `mdat` copy of every colour and alpha packet plus the container
/// headers against `limit` before that copy is allocated. The packets stay
/// live in `seq` while the muxer duplicates them, so this extra working set
/// must fit under the same ceiling that already bounds the encoder.
fn charge_mdat_copy(
    seq: &ImageSequence<'_>,
    path: &Path,
    limit: u64,
) -> Result<u64, PipelineError> {
    let error = |reason: String| PipelineError::EncodeFailed {
        path: path.to_path_buf(),
        reason,
    };
    let media_duration = seq.color.iter().fold(0_u64, |sum, sample| {
        sum.saturating_add(u64::from(sample.duration_ms))
    });
    let duration = track_duration(seq.loop_count, media_duration)?;
    // Widest box variants bound the header: sizes depend on whether offsets
    // need 64-bit fields, never on the offset values themselves.
    let header = {
        let ftyp = ftyp_box(seq.codec);
        let Some(meta) = meta_box(seq, true, 0, 0, 0, 0) else {
            return Err(error(
                "image sequence dimensions cannot be represented in ispe/clap".to_owned(),
            ));
        };
        let Some(moov) = moov_box(seq, media_duration, duration, true, true, 0, 0) else {
            return Err(error(
                "image sequence dimensions cannot be represented in ispe/clap".to_owned(),
            ));
        };
        ftyp.len()
            .checked_add(meta.len())
            .and_then(|len| len.checked_add(moov.len()))
            .and_then(|len| len.checked_add(MAX_MDAT_HEADER_LEN))
    }
    .ok_or_else(|| error("image sequence header exceeds usize".to_owned()))?;
    let packets = seq
        .color
        .iter()
        .chain(seq.alpha.iter())
        .try_fold(0_u64, |sum, sample| {
            let len = u64::try_from(sample.data.len())
                .map_err(|_| error("image sequence packet length exceeds u64".to_owned()))?;
            sum.checked_add(len)
                .ok_or_else(|| error("image sequence packet bytes overflow u64".to_owned()))
        })?;
    let charge = u64::try_from(header)
        .map_err(|_| error("image sequence header exceeds u64".to_owned()))?
        .checked_add(packets)
        .ok_or_else(|| error("image sequence mdat charge overflows u64".to_owned()))?;
    if charge > limit {
        return Err(error(format!(
            "image sequence mdat copy ({charge} bytes including container headers) exceeds the {limit}-byte animation memory limit"
        )));
    }
    Ok(charge)
}

/// Writes one image sequence into an open staging file.
///
/// The caller owns the staging file and commits it only after this function
/// returns successfully. Frame 0 lives once in `mdat` and is referenced both
/// by the animation sample table and by the primary still item.
// The two-pass offset resolution and the final ordered writes are one linear
// pass over the same mdat ranges so every offset is checked once.
#[allow(
    clippy::too_many_lines,
    reason = "two-pass offset resolution and ordered writes share one mdat range walk"
)]
pub(crate) fn write_image_sequence(
    file: &File,
    path: &Path,
    seq: &ImageSequence<'_>,
) -> Result<(), PipelineError> {
    let error = |reason: String| PipelineError::EncodeFailed {
        path: path.to_path_buf(),
        reason,
    };
    if seq.color.is_empty() {
        return Err(error("image sequence has no frames".to_owned()));
    }
    if !seq.alpha.is_empty() && seq.alpha.len() != seq.color.len() {
        return Err(error("alpha track has a different frame count".to_owned()));
    }
    if seq.width == 0 || seq.height == 0 {
        return Err(error("image sequence has zero dimensions".to_owned()));
    }
    charge_mdat_copy(seq, path, ANIM_MEMORY_LIMIT)?;

    let mut mdat = Vec::new();
    let mut color_ranges: Vec<(usize, usize)> = Vec::with_capacity(seq.color.len());
    for sample in seq.color {
        let start = mdat.len();
        mdat.extend_from_slice(&sample.data);
        color_ranges.push((start, sample.data.len()));
    }
    let mut alpha_ranges: Vec<(usize, usize)> = Vec::with_capacity(seq.alpha.len());
    for sample in seq.alpha {
        let start = mdat.len();
        mdat.extend_from_slice(&sample.data);
        alpha_ranges.push((start, sample.data.len()));
    }
    let media_duration = seq.color.iter().fold(0_u64, |sum, sample| {
        sum.saturating_add(u64::from(sample.duration_ms))
    });
    let duration = track_duration(seq.loop_count, media_duration)?;
    let wide = duration > u64::from(u32::MAX) || media_duration > u64::from(u32::MAX);
    let ftyp = ftyp_box(seq.codec);
    let mdat_header_len =
        if mdat.len().saturating_add(8) <= usize::try_from(u32::MAX).unwrap_or(usize::MAX) {
            8
        } else {
            16
        };

    let mut wide_offsets = false;
    let mut iloc64 = false;
    let (meta, moov) = {
        let mut built = None;
        for _ in 0..4 {
            let Some(meta) = meta_box(
                seq,
                iloc64,
                0,
                color_ranges[0].1,
                0,
                alpha_ranges.first().map_or(0, |range| range.1),
            ) else {
                return Err(error(
                    "image sequence dimensions cannot be represented in ispe/clap".to_owned(),
                ));
            };
            let moov = moov_box(seq, media_duration, duration, wide, wide_offsets, 0, 0)
                .ok_or_else(|| {
                    error("image sequence dimensions cannot be represented".to_owned())
                })?;
            let start = u64::try_from(
                ftyp.len()
                    .saturating_add(meta.len())
                    .saturating_add(moov.len())
                    .saturating_add(mdat_header_len),
            )
            .map_err(|_| error("image sequence header exceeds u64".to_owned()))?;
            // Both chunk offsets and `iloc` extents point inside `mdat`; using
            // the end of the payload (with checked addition) makes sure an
            // intra-`mdat` offset past 4 GiB can never clamp via
            // `unwrap_or(u32::MAX)` when the boxes are rebuilt.
            let total_mdat_payload = u64::try_from(mdat.len()).unwrap_or(u64::MAX);
            let need_wide_offsets = start
                .checked_add(total_mdat_payload)
                .is_none_or(|end| end > u64::from(u32::MAX));
            let need_co64 = need_wide_offsets;
            let need_iloc64 = need_wide_offsets;
            if need_co64 == wide_offsets && need_iloc64 == iloc64 {
                built = Some((meta, moov));
                break;
            }
            wide_offsets = need_co64;
            iloc64 = need_iloc64;
        }
        built.ok_or_else(|| error("image sequence offset layout did not converge".to_owned()))?
    };
    let header = mdat_header(mdat.len());
    let mdat_start = u64::try_from(
        ftyp.len()
            .saturating_add(meta.len())
            .saturating_add(moov.len())
            .saturating_add(header.len()),
    )
    .map_err(|_| error("image sequence header exceeds u64".to_owned()))?;
    let color_offset =
        mdat_start.saturating_add(u64::try_from(color_ranges[0].0).unwrap_or(u64::MAX));
    let alpha_offset = alpha_ranges.first().map_or(0, |range| {
        mdat_start.saturating_add(u64::try_from(range.0).unwrap_or(u64::MAX))
    });
    // One final rebuild with the resolved absolute offsets. The box sizes do
    // not depend on the offset values, so no further iteration is needed.
    let Some(meta) = meta_box(
        seq,
        iloc64,
        color_offset,
        color_ranges[0].1,
        alpha_offset,
        alpha_ranges.first().map_or(0, |range| range.1),
    ) else {
        return Err(error(
            "image sequence dimensions cannot be represented in ispe/clap".to_owned(),
        ));
    };
    let moov = moov_box(
        seq,
        media_duration,
        duration,
        wide,
        wide_offsets,
        color_offset,
        alpha_offset,
    )
    .ok_or_else(|| error("image sequence dimensions cannot be represented".to_owned()))?;

    let mut out = BufWriter::new(file);
    out.write_all(&ftyp).map_err(|source| PipelineError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    out.write_all(&meta).map_err(|source| PipelineError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    out.write_all(&moov).map_err(|source| PipelineError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    out.write_all(&header).map_err(|source| PipelineError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    out.write_all(&mdat).map_err(|source| PipelineError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    out.flush().map_err(|source| PipelineError::Io {
        path: path.to_path_buf(),
        source,
    })
}

#[cfg(test)]
#[allow(
    dead_code,
    unused_imports,
    unused_variables,
    reason = "test helpers are shared across feature-gated test modules in granular mobile profiles"
)]
mod tests {
    use super::*;

    #[test]
    fn infinite_duration_matches_box_version() {
        let max_u32 = u64::from(u32::MAX);
        let v0 = track_duration(AnimationLoop::Infinite, max_u32).unwrap_or(0);
        let v1 = track_duration(AnimationLoop::Infinite, max_u32.saturating_add(1)).unwrap_or(0);
        assert_eq!(v0, max_u32);
        assert_eq!(v1, u64::MAX);

        let tkhd_v0 = tkhd_box(1, v0, false, false, 16, 16);
        let (version0, _, body0) = parse_full_box(b"tkhd", &tkhd_v0).unwrap_or_default();
        assert_eq!(version0, 0);
        let raw0 = body0
            .get(16..20)
            .and_then(|raw| <[u8; 4]>::try_from(raw).ok());
        assert_eq!(raw0.map(u32::from_be_bytes), Some(u32::MAX));

        let tkhd_v1 = tkhd_box(1, v1, true, false, 16, 16);
        let (version1, _, body1) = parse_full_box(b"tkhd", &tkhd_v1).unwrap_or_default();
        assert_eq!(version1, 1);
        let raw1 = body1
            .get(24..32)
            .and_then(|raw| <[u8; 8]>::try_from(raw).ok());
        assert_eq!(raw1.map(u64::from_be_bytes), Some(u64::MAX));
    }

    fn stts_entries(stbl: &[u8]) -> Vec<(u32, u32)> {
        let content = child_box(stbl, b"stbl").unwrap_or_default();
        let (_, _, body) = parse_full_box(b"stts", content).unwrap_or_default();
        let count = body
            .get(0..4)
            .and_then(|raw| <[u8; 4]>::try_from(raw).ok())
            .map_or(0_usize, |raw| {
                usize::try_from(u32::from_be_bytes(raw)).unwrap_or(0)
            });
        body.get(4..)
            .unwrap_or_default()
            .as_chunks::<8>()
            .0
            .iter()
            .take(count)
            .filter_map(|chunk| {
                let run = <[u8; 4]>::try_from(chunk.get(0..4)?).ok()?;
                let delta = <[u8; 4]>::try_from(chunk.get(4..8)?).ok()?;
                Some((u32::from_be_bytes(run), u32::from_be_bytes(delta)))
            })
            .collect()
    }

    #[test]
    fn stts_collapses_consecutive_equal_durations() {
        let codec = SeqCodecConfig::Avif(vec![0; 4]);
        let samples = |durations: &[u32]| -> Vec<SeqSample> {
            durations
                .iter()
                .map(|&duration_ms| SeqSample {
                    data: vec![0],
                    duration_ms,
                    keyframe: false,
                })
                .collect()
        };

        let constant = samples(&[100, 100, 100, 100]);
        let stbl = stbl_box(&codec, 16, 16, false, &constant, 0, false);
        assert_eq!(stts_entries(&stbl), vec![(4, 100)]);

        let mixed = samples(&[100, 100, 50, 50, 50, 100]);
        let stbl = stbl_box(&codec, 16, 16, false, &mixed, 0, false);
        assert_eq!(stts_entries(&stbl), vec![(2, 100), (3, 50), (1, 100)]);
    }

    fn elst_entries(bytes: &[u8]) -> Vec<(u64, u64)> {
        let edts = child_box(bytes, b"edts").unwrap_or_default();
        let (version, _, body) = parse_full_box(b"elst", edts).unwrap_or_default();
        let count = body
            .get(0..4)
            .and_then(|raw| <[u8; 4]>::try_from(raw).ok())
            .map_or(0_usize, |raw| {
                usize::try_from(u32::from_be_bytes(raw)).unwrap_or(0)
            });
        let (dur_len, stride) = if version == 1 { (8, 20) } else { (4, 12) };
        (0..count)
            .filter_map(|index| {
                let start = 4 + index * stride;
                let segment = body.get(start..start + dur_len)?;
                let media_time = body.get(start + dur_len..start + dur_len * 2)?;
                let segment = if version == 1 {
                    u64::from_be_bytes(<[u8; 8]>::try_from(segment).ok()?)
                } else {
                    u64::from(u32::from_be_bytes(<[u8; 4]>::try_from(segment).ok()?))
                };
                let media_time = if version == 1 {
                    u64::from_be_bytes(<[u8; 8]>::try_from(media_time).ok()?)
                } else {
                    u64::from(u32::from_be_bytes(<[u8; 4]>::try_from(media_time).ok()?))
                };
                Some((segment, media_time))
            })
            .collect()
    }

    fn elst_flags(bytes: &[u8]) -> u32 {
        let edts = child_box(bytes, b"edts").unwrap_or_default();
        parse_full_box(b"elst", edts).map_or(0, |(_, flags, _)| flags)
    }

    #[test]
    fn finite_loops_use_one_repeating_edit_entry() {
        let once = AnimationLoop::Times(std::num::NonZeroU16::MIN);
        let thrice =
            AnimationLoop::Times(std::num::NonZeroU16::new(3).unwrap_or(std::num::NonZeroU16::MIN));
        let media_duration = 100_u64;

        for wide in [false, true] {
            let single = elst_box(once, media_duration, wide);
            assert_eq!(elst_entries(&single), vec![(100, 0)]);
            assert_eq!(elst_flags(&single), 0);

            let repeated = elst_box(thrice, media_duration, wide);
            // libavif rejects a repeating edit list with entry_count > 1.
            assert_eq!(elst_entries(&repeated), vec![(100, 0)]);
            assert_eq!(elst_flags(&repeated), 1);
        }
        assert_eq!(
            track_duration(thrice, media_duration).unwrap_or(0),
            300,
            "tkhd duration still spans every play"
        );
        let infinite = elst_box(AnimationLoop::Infinite, media_duration, false);
        assert_eq!(elst_entries(&infinite).len(), 1);
        assert_eq!(elst_flags(&infinite), 1);

        // The test-only loop reader recovers the count from tkhd/elst.
        for loop_count in [once, thrice, AnimationLoop::Infinite] {
            let duration = track_duration(loop_count, media_duration).unwrap_or(0);
            let trak = box_bytes(
                b"trak",
                &[
                    tkhd_box(1, duration, false, false, 16, 12),
                    elst_box(loop_count, media_duration, false),
                ]
                .concat(),
            );
            assert_eq!(read_loop_count(&box_bytes(b"moov", &trak)), loop_count);
        }
    }

    type IprpGeometry = ((u32, u32), (u32, u32), (i32, i32));

    fn iprp_geometry(iprp: &[u8]) -> Option<IprpGeometry> {
        let body = child_box(iprp, b"iprp")?;
        let ipco = child_box(body, b"ipco")?;
        let mut size = None;
        let mut crop = None;
        for (kind, payload) in child_boxes(ipco) {
            if kind == *b"ispe" {
                size = Some((
                    u32::from_be_bytes(<[u8; 4]>::try_from(payload.get(4..8)?).ok()?),
                    u32::from_be_bytes(<[u8; 4]>::try_from(payload.get(8..12)?).ok()?),
                ));
            } else if kind == *b"clap" {
                crop = Some((
                    (
                        u32::from_be_bytes(<[u8; 4]>::try_from(payload.get(0..4)?).ok()?),
                        u32::from_be_bytes(<[u8; 4]>::try_from(payload.get(8..12)?).ok()?),
                    ),
                    (
                        i32::from_be_bytes(<[u8; 4]>::try_from(payload.get(16..20)?).ok()?),
                        i32::from_be_bytes(<[u8; 4]>::try_from(payload.get(24..28)?).ok()?),
                    ),
                ));
            }
        }
        let size = size?;
        let (visible, offset) = crop?;
        Some((size, visible, offset))
    }

    fn sample_sequence<'a>(
        codec: &'a SeqCodecConfig,
        width: u32,
        height: u32,
        samples: &'a [SeqSample],
    ) -> ImageSequence<'a> {
        ImageSequence {
            width,
            height,
            codec,
            alpha_codec: None,
            color: samples,
            alpha: &[],
            loop_count: AnimationLoop::Times(std::num::NonZeroU16::MIN),
        }
    }

    #[test]
    fn ispe_is_coded_size_and_clap_carries_display_size() {
        let samples = [SeqSample {
            data: vec![0],
            duration_ms: 100,
            keyframe: true,
        }];

        let avif = SeqCodecConfig::Avif(vec![0; 4]);
        let iprp = iprp_box(&sample_sequence(&avif, 16, 12, &samples)).unwrap_or_default();
        // rav1e codes the 16x12 frame as 16x16; the crop is 16x12 at the top-left.
        assert_eq!(iprp_geometry(&iprp), Some(((16, 16), (16, 12), (0, -4))));
        let mut meta_body = Vec::new();
        meta_body.extend_from_slice(&full_box(b"pitm", 0, 0, &1_u16.to_be_bytes()));
        meta_body.extend_from_slice(&iprp);
        assert_eq!(
            primary_dimensions(&full_box(b"meta", 0, 0, &meta_body)),
            Some((16, 12))
        );

        let heic = SeqCodecConfig::Heic(HevcConfigData {
            profile_idc: 1,
            level_idc: 1,
            chroma_format: 2,
            bit_depth_luma: 8,
            bit_depth_chroma: 8,
            nal_units: Vec::new(),
        });
        let iprp = iprp_box(&sample_sequence(&heic, 15, 17, &samples)).unwrap_or_default();
        assert_eq!(iprp_geometry(&iprp), Some(((16, 18), (15, 17), (-1, -1))));
    }

    #[test]
    fn primary_dimensions_uses_primary_item_associations() {
        let mut props = Vec::new();
        props.extend_from_slice(&ispe_box(320, 240)); // unrelated thumbnail
        props.extend_from_slice(&ispe_box(1600, 1200)); // primary item
        let ipco = box_bytes(b"ipco", &props);
        let mut associations = Vec::new();
        push_u32(&mut associations, 2);
        push_u16(&mut associations, 10); // thumbnail item
        associations.push(1);
        associations.push(0x80 | 1); // essential
        push_u16(&mut associations, 1); // pitm says item 1 is primary
        associations.push(1);
        associations.push(2); // non-essential association still resolves
        let ipma = full_box(b"ipma", 0, 0, &associations);
        let iprp = box_bytes(b"iprp", &[ipco, ipma].concat());
        let mut meta_body = Vec::new();
        meta_body.extend_from_slice(&full_box(b"pitm", 0, 0, &1_u16.to_be_bytes()));
        meta_body.extend_from_slice(&iprp);
        assert_eq!(
            primary_dimensions(&full_box(b"meta", 0, 0, &meta_body)),
            Some((1600, 1200))
        );
    }

    fn stsd_sample_dimensions(trak: &[u8]) -> Option<(u32, u32)> {
        let mdia = child_box(trak, b"mdia")?;
        let minf = child_box(mdia, b"minf")?;
        let stbl = child_box(minf, b"stbl")?;
        let (_, _, stsd) = parse_full_box(b"stsd", stbl)?;
        let entry = child_boxes(stsd.get(4..)?)
            .find(|(kind, _)| *kind == *b"av01")?
            .1;
        // VisualSampleEntry: 6 reserved + 2 data_reference_index + 16 reserved
        // bytes come before the 16-bit width and height fields.
        let width = u16::from_be_bytes(<[u8; 2]>::try_from(entry.get(24..26)?).ok()?);
        let height = u16::from_be_bytes(<[u8; 2]>::try_from(entry.get(26..28)?).ok()?);
        Some((u32::from(width), u32::from(height)))
    }

    #[test]
    fn stsd_uses_coded_dimensions_for_color_and_alpha() {
        let samples = [SeqSample {
            data: vec![0],
            duration_ms: 100,
            keyframe: true,
        }];
        let codec = SeqCodecConfig::Avif(vec![0; 4]);
        let color_only = sample_sequence(&codec, 16, 12, &samples);
        let with_alpha = ImageSequence {
            alpha: &samples,
            ..sample_sequence(&codec, 16, 12, &samples)
        };
        for seq in [&color_only, &with_alpha] {
            let moov = moov_box(seq, 100, 100, false, false, 0, 0).unwrap_or_default();
            let moov_payload = child_box(&moov, b"moov").unwrap_or_default();
            let traks: Vec<&[u8]> = child_boxes(moov_payload)
                .filter(|(kind, _)| *kind == *b"trak")
                .map(|(_, body)| body)
                .collect();
            assert_eq!(traks.len(), if seq.alpha.is_empty() { 1 } else { 2 });
            for trak in traks {
                // AV1 codes the 16x12 frame as 16x16; the visible crop lives
                // in `clap`, not in the sample entry.
                assert_eq!(stsd_sample_dimensions(trak), Some((16, 16)));
                let (_, _, tkhd) = parse_full_box(b"tkhd", trak).unwrap_or_default();
                let field = |at: usize| {
                    tkhd.get(at..at.saturating_add(4))
                        .and_then(|raw| <[u8; 4]>::try_from(raw).ok())
                        .map(|raw| u32::from_be_bytes(raw) >> 16)
                };
                assert_eq!((field(72), field(76)), (Some(16), Some(12)));
            }
        }
    }

    #[test]
    fn primary_dimensions_reads_version1_pitm_item_id() {
        let mut props = Vec::new();
        props.extend_from_slice(&ispe_box(8, 8)); // decoy if the ID is truncated to 1
        props.extend_from_slice(&ispe_box(320, 240)); // thumbnail, listed first
        props.extend_from_slice(&ispe_box(1600, 1200)); // actual primary item
        let ipco = box_bytes(b"ipco", &props);
        let mut associations = Vec::new();
        push_u32(&mut associations, 3);
        for (id, index) in [(1_u32, 1_u8), (10, 2), (65537, 3)] {
            push_u32(&mut associations, id); // version-1 ipma uses 32-bit IDs
            associations.push(1);
            associations.push(0x80 | index);
        }
        let ipma = full_box(b"ipma", 1, 0, &associations);
        let iprp = box_bytes(b"iprp", &[ipco, ipma].concat());
        let mut meta_body = Vec::new();
        meta_body.extend_from_slice(&full_box(b"pitm", 1, 0, &65537_u32.to_be_bytes()));
        meta_body.extend_from_slice(&iprp);
        assert_eq!(
            primary_dimensions(&full_box(b"meta", 0, 0, &meta_body)),
            Some((1600, 1200))
        );
    }

    #[test]
    fn primary_coded_dimensions_ignores_clap_crop() {
        let mut props = Vec::new();
        props.extend_from_slice(&ispe_box(512, 512));
        props.extend_from_slice(&clap_box(512, 512, 128, 128).unwrap_or_default());
        let ipco = box_bytes(b"ipco", &props);
        let mut associations = Vec::new();
        push_u32(&mut associations, 1);
        push_u16(&mut associations, 1);
        associations.push(2);
        associations.push(0x80 | 1);
        associations.push(0x80 | 2);
        let ipma = full_box(b"ipma", 0, 0, &associations);
        let iprp = box_bytes(b"iprp", &[ipco, ipma].concat());
        let mut meta_body = Vec::new();
        meta_body.extend_from_slice(&full_box(b"pitm", 0, 0, &1_u16.to_be_bytes()));
        meta_body.extend_from_slice(&iprp);
        let meta = full_box(b"meta", 0, 0, &meta_body);
        assert_eq!(primary_dimensions(&meta), Some((128, 128)));
        assert_eq!(primary_coded_dimensions(&meta), Some((512, 512)));
    }

    #[test]
    fn mdat_copy_is_charged_against_the_memory_limit() {
        let codec = SeqCodecConfig::Avif(vec![0; 4]);
        let samples: Vec<SeqSample> = (0..2)
            .map(|_| SeqSample {
                data: vec![0; 512],
                duration_ms: 100,
                keyframe: true,
            })
            .collect();
        let color_only = sample_sequence(&codec, 16, 12, &samples);
        let with_alpha = ImageSequence {
            alpha: &samples,
            ..sample_sequence(&codec, 16, 12, &samples)
        };
        let path = Path::new("isobmff-sequence");
        let color_charge = charge_mdat_copy(&color_only, path, ANIM_MEMORY_LIMIT).unwrap_or(0);
        let alpha_charge = charge_mdat_copy(&with_alpha, path, ANIM_MEMORY_LIMIT).unwrap_or(0);
        assert!(alpha_charge >= color_charge.saturating_add(512));
        assert!(matches!(
            charge_mdat_copy(&with_alpha, path, alpha_charge.saturating_sub(1)),
            Err(crate::PipelineError::EncodeFailed { .. })
        ));
    }
}
