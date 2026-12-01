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

/// NAL length-prefix width used by both the HEVC samples and its `hvcC`.
const NAL_LENGTH_SIZE: u8 = 4;
const ALPHA_URN: &[u8] = b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha\0";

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
    /// The four-byte `av1C` payload produced by rav1e's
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
    // Item 1: ispe, pixi, colr, codec config (all essential).
    let mut item = Vec::new();
    push_u16(&mut item, 1);
    item.push(4);
    for index in 1_u8..=4 {
        item.push(0x80 | index);
    }
    body.extend_from_slice(&item);
    if has_alpha {
        // Item 2: auxC, ispe, pixi, monochrome codec config.
        let mut item = Vec::new();
        push_u16(&mut item, 2);
        item.push(4);
        for index in 5_u8..=8 {
            item.push(0x80 | index);
        }
        body.extend_from_slice(&item);
    }
    full_box(b"ipma", 0, 0, &body)
}

fn iprp_box(seq: &ImageSequence<'_>) -> Vec<u8> {
    let mut props = Vec::new();
    props.extend_from_slice(&ispe_box(seq.width, seq.height));
    props.extend_from_slice(&pixi_box(3));
    props.extend_from_slice(&colr_box());
    props.extend_from_slice(&seq.codec.config_box());
    if !seq.alpha.is_empty() {
        props.extend_from_slice(&auxc_box());
        props.extend_from_slice(&ispe_box(seq.width, seq.height));
        props.extend_from_slice(&pixi_box(1));
        props.extend_from_slice(&seq.alpha_codec.as_ref().map_or_else(
            || seq.codec.alpha_variant().config_box(),
            SeqCodecConfig::config_box,
        ));
    }
    let ipco = box_bytes(b"ipco", &props);
    let mut body = Vec::with_capacity(ipco.len() + 64);
    body.extend_from_slice(&ipco);
    body.extend_from_slice(&ipma_box(!seq.alpha.is_empty()));
    box_bytes(b"iprp", &body)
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
) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&hdlr_box(b"pict"));
    let mut pitm = Vec::new();
    push_u16(&mut pitm, 1);
    body.extend_from_slice(&full_box(b"pitm", 0, 0, &pitm));
    body.extend_from_slice(&iinf_box(!seq.alpha.is_empty(), seq.codec));
    body.extend_from_slice(&iprp_box(seq));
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
    full_box(b"meta", 0, 0, &body)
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
    // A finite loop is written as one standard edit entry per play so external
    // players repeat the sequence too; the private flag bit stays for fastconv's
    // own test-only loop-count reader. Their durations now agree with `tkhd`.
    let plays = match loop_count {
        AnimationLoop::Times(times) => u64::from(times.get()),
        AnimationLoop::Infinite => 1,
    };
    let mut body = Vec::new();
    push_u32(&mut body, u32::try_from(plays).unwrap_or(u32::MAX));
    for _ in 0..plays {
        if wide {
            push_u64(&mut body, media_duration);
            push_u64(&mut body, 0); // media_time
        } else {
            push_u32(&mut body, u32::try_from(media_duration).unwrap_or(u32::MAX));
            push_u32(&mut body, 0); // media_time
        }
        push_u16(&mut body, 1); // media_rate_integer
        push_u16(&mut body, 0); // media_rate_fraction
    }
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
    width: u32,
    height: u32,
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
    body.extend_from_slice(&stsd_box(codec, width, height, alpha));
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
    reason = "one track descriptor carries header, edit, media and sample-table facts"
)]
fn trak_box(
    track_id: u32,
    handler: &[u8; 4],
    hidden: bool,
    codec: &SeqCodecConfig,
    width: u32,
    height: u32,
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
        width,
        height,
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
) -> Vec<u8> {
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
            track_duration,
            seq.loop_count,
            media_duration,
            seq.alpha,
            alpha_offset,
            wide,
            wide_offsets,
        ));
    }
    box_bytes(b"moov", &body)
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
            tkhd.get(28..36)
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

fn child_box<'a>(bytes: &'a [u8], wanted: &[u8; 4]) -> Option<&'a [u8]> {
    child_boxes(bytes)
        .find(|(kind, _)| kind == wanted)
        .map(|(_, content)| content)
}

/// Reads the primary image dimensions from `meta/iprp/ipco/ispe` without
/// decoding any pixels. Used by the HEIC sequence demuxer for still files.
pub(crate) fn primary_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    let meta = child_box(bytes, b"meta")?;
    let meta = meta.get(4..)?; // meta is a FullBox
    let iprp = child_box(meta, b"iprp")?;
    let ipco = child_box(iprp, b"ipco")?;
    let ispe = child_box(ipco, b"ispe")?;
    let width = u32::from_be_bytes(<[u8; 4]>::try_from(ispe.get(4..8)?).ok()?);
    let height = u32::from_be_bytes(<[u8; 4]>::try_from(ispe.get(8..12)?).ok()?);
    (width > 0 && height > 0).then_some((width, height))
}

#[cfg(test)]
fn parse_full_box<'a>(kind: &[u8; 4], parent: &'a [u8]) -> Option<(u8, u32, &'a [u8])> {
    let content = child_box(parent, kind)?;
    let version = *content.first()?;
    let flags = u32::from_be_bytes([0, *content.get(1)?, *content.get(2)?, *content.get(3)?]);
    Some((version, flags, content.get(4..)?))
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
            let meta = meta_box(
                seq,
                iloc64,
                0,
                color_ranges[0].1,
                0,
                alpha_ranges.first().map_or(0, |range| range.1),
            );
            let moov = moov_box(seq, media_duration, duration, wide, wide_offsets, 0, 0);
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
    let meta = meta_box(
        seq,
        iloc64,
        color_offset,
        color_ranges[0].1,
        alpha_offset,
        alpha_ranges.first().map_or(0, |range| range.1),
    );
    let moov = moov_box(
        seq,
        media_duration,
        duration,
        wide,
        wide_offsets,
        color_offset,
        alpha_offset,
    );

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

    #[test]
    fn finite_loops_write_one_edit_entry_per_play() {
        let once = AnimationLoop::Times(std::num::NonZeroU16::MIN);
        let thrice =
            AnimationLoop::Times(std::num::NonZeroU16::new(3).unwrap_or(std::num::NonZeroU16::MIN));
        let media_duration = 100_u64;

        assert_eq!(
            elst_entries(&elst_box(once, media_duration, false)),
            vec![(100, 0)]
        );
        let expected = vec![(100, 0), (100, 0), (100, 0)];
        assert_eq!(
            elst_entries(&elst_box(thrice, media_duration, false)),
            expected
        );
        assert_eq!(
            elst_entries(&elst_box(thrice, media_duration, true)),
            expected
        );
        assert_eq!(
            track_duration(thrice, media_duration).unwrap_or(0),
            300,
            "tkhd duration must span every edit entry"
        );
        assert_eq!(
            elst_entries(&elst_box(AnimationLoop::Infinite, media_duration, false)).len(),
            1
        );
    }
}
