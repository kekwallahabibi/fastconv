//! Dependency-free AVIF still-image muxing (ISO/IEC 14496-12 + MIAF).
//!
//! `fc-avif-mux` is fastconv's in-tree replacement for the external
//! `avif-serialize` crate. It exposes only the surface fastconv uses: an
//! [`Aviffy`] builder that wraps an already-encoded AV1 colour item (and an
//! optional auxiliary alpha item) in the `ftyp`/`meta`/`mdat` box structure
//! an AVIF still image needs, plus the [`serialize_to_vec`] convenience
//! function for the default configuration.
//!
//! The emitted layout is byte-exact: `ftyp`, then a `meta` box holding
//! `hdlr`, `pitm`, `iloc`, `iinf`, `iref` (alpha only) and `iprp`
//! (`ipco` properties `ispe`, `av1C`, `pixi`, optional `colr`, then the
//! alpha `av1C`/`pixi`/`auxC` properties, then optional `irot`/`imir`),
//! then `mdat`. Inside `mdat` the alpha payload is stored first and the
//! colour payload second, matching the `iloc` entries that point at them.

#![forbid(unsafe_code)]

use std::io::{self, Write};

/// H.273 colour primaries values used in the `colr` `nclx` box.
pub mod constants {
    /// Colour primaries (H.273), written as `u16` big-endian in `nclx`.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    #[repr(u16)]
    pub enum ColorPrimaries {
        /// Reserved.
        Reserved = 0,
        /// BT.709.
        #[default]
        Bt709 = 1,
        /// Unspecified.
        Unspecified = 2,
        /// BT.470 System M.
        Bt470M = 4,
        /// BT.470 System B/G.
        Bt470Bg = 5,
        /// SMPTE 170M primaries.
        Smpte170M = 6,
        /// SMPTE 240M primaries.
        Smpte240M = 7,
        /// Generic film primaries.
        GenericFilm = 8,
        /// BT.2020 primaries.
        Bt2020 = 9,
        /// SMPTE ST 428-1 (XYZ) primaries.
        Smpte428 = 10,
        /// SMPTE RP 431-2 (DCI P3) primaries.
        Smpte431 = 11,
        /// SMPTE EG 432-1 (Display P3) primaries.
        Smpte432 = 12,
        /// JEDEC P22 primaries.
        JedecP22 = 22,
    }

    impl ColorPrimaries {
        /// The H.273 value written into the `nclx` box.
        #[must_use]
        pub const fn value(self) -> u16 {
            self as u16
        }
    }

    /// Transfer characteristics (H.273), written as `u16` big-endian in `nclx`.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    #[repr(u16)]
    pub enum TransferCharacteristics {
        /// Reserved.
        Reserved = 0,
        /// BT.709 transfer characteristics.
        Bt709 = 1,
        /// Unspecified.
        Unspecified = 2,
        /// BT.470 System M gamma.
        Bt470M = 4,
        /// BT.470 System B/G gamma.
        Bt470Bg = 5,
        /// BT.601 / SMPTE 170M transfer characteristics.
        Bt601 = 6,
        /// SMPTE 240M transfer characteristics.
        Smpte240M = 7,
        /// Linear transfer characteristics.
        Linear = 8,
        /// Logarithmic transfer characteristics.
        Logarithmic = 9,
        /// Logarithmic with square-root segment.
        LogarithmicSqrt = 10,
        /// IEC 61966-2-4 (`xvYCC`) transfer characteristics.
        Iec61966_2_4 = 11,
        /// BT.1361 extended colour gamut transfer characteristics.
        Bt1361 = 12,
        /// IEC 61966-2-1 sRGB transfer characteristics.
        #[default]
        Srgb = 13,
        /// BT.2020 10-bit transfer characteristics.
        Bt2020_10Bit = 14,
        /// BT.2020 12-bit transfer characteristics.
        Bt2020_12Bit = 15,
        /// SMPTE ST 2084 perceptually uniform quantization (PQ).
        Smpte2084 = 16,
        /// SMPTE ST 428-1 transfer characteristics.
        Smpte428 = 17,
        /// ARIB STD-B67 hybrid log-gamma (HLG) transfer characteristics.
        AribStdB67 = 18,
    }

    impl TransferCharacteristics {
        /// The H.273 value written into the `nclx` box.
        #[must_use]
        pub const fn value(self) -> u16 {
            self as u16
        }
    }

    /// Matrix coefficients (H.273), written as `u16` big-endian in `nclx`.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    #[repr(u16)]
    pub enum MatrixCoefficients {
        /// RGB (identity / GBR).
        Rgb = 0,
        /// BT.709 matrix coefficients.
        Bt709 = 1,
        /// Unspecified.
        Unspecified = 2,
        /// FCC Title 47 CFR 73.858 matrix coefficients.
        Fcc = 4,
        /// BT.470 System B/G matrix coefficients.
        Bt470Bg = 5,
        /// BT.601 / SMPTE 170M matrix coefficients.
        #[default]
        Bt601 = 6,
        /// SMPTE 240M matrix coefficients.
        Smpte240M = 7,
        /// `YCgCo` matrix coefficients.
        Ycgco = 8,
        /// BT.2020 non-constant luminance matrix coefficients.
        Bt2020NonConstantLuminance = 9,
        /// BT.2020 constant luminance matrix coefficients.
        Bt2020ConstantLuminance = 10,
        /// SMPTE ST 2085 luma/chroma decomposition matrix coefficients.
        Smpte2085 = 11,
        /// Chromaticity-derived non-constant luminance matrix coefficients.
        ChromaticityDerivedNonConstantLuminance = 12,
        /// Chromaticity-derived constant luminance matrix coefficients.
        ChromaticityDerivedConstantLuminance = 13,
    }

    impl MatrixCoefficients {
        /// The H.273 value written into the `nclx` box.
        #[must_use]
        pub const fn value(self) -> u16 {
            self as u16
        }
    }
}

use constants::{ColorPrimaries, MatrixCoefficients, TransferCharacteristics};

/// Item type of both the colour item and the auxiliary alpha item.
const ITEM_TYPE_AV01: &[u8; 4] = b"av01";
/// `auxC` payload: the alpha auxiliary-item type URN, NUL terminated.
const AUX_ALPHA_URN: &[u8] = b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha\x00";
/// Total size of the fixed `ftyp` box (major brand, minor version, two
/// compatible brands).
const FTYP_SIZE: u32 = 24;
/// Total size of the `hdlr` box, including the empty handler name.
const HDLR_SIZE: u32 = 33;
/// Total size of the `pitm` box (full box plus one `u16` item id).
const PITM_SIZE: u32 = 14;
/// Total size of one `infe` entry.
const INFE_SIZE: u32 = 21;
/// Total size of the `ispe` property box.
const ISPE_SIZE: u32 = 20;
/// Total size of one `av1C` property box (four payload bytes).
const AV1C_SIZE: u32 = 12;
/// Total size of the colour `pixi` property box (three channels).
const COLOR_PIXI_SIZE: u32 = 16;
/// Total size of the alpha `pixi` property box (one channel).
const ALPHA_PIXI_SIZE: u32 = 14;
/// Total size of the `colr` box (`nclx` payload is seven bytes).
const COLR_SIZE: u32 = 19;
/// Total size of the `auxC` property box.
const AUXC_SIZE: u32 = 56;
/// Total size of one `auxl`/`prem` reference entry box.
const REFERENCE_SIZE: u32 = 14;
/// Total size of an `irot` or `imir` property box (one payload byte).
const ROTATION_MIRROR_SIZE: u32 = 9;
/// Builder flag: colour item is monochrome.
const FLAG_MONOCHROME: u8 = 1 << 0;
/// Builder flag: colour is full range.
const FLAG_FULL_COLOR_RANGE: u8 = 1 << 1;
/// Builder flag: alpha item is premultiplied.
const FLAG_PREMULTIPLIED_ALPHA: u8 = 1 << 2;
/// Builder flag: emit a mirror property.
const FLAG_MIRROR: u8 = 1 << 3;
/// Builder flag: chroma subsampling in x.
const FLAG_SUBSAMPLE_X: u8 = 1 << 4;
/// Builder flag: chroma subsampling in y.
const FLAG_SUBSAMPLE_Y: u8 = 1 << 5;

/// Precomputed box sizes, property indices and `mdat` offsets for one
/// image, derived from the builder configuration before any byte is written.
struct Layout {
    item_count: u16,
    needs_colr: bool,
    has_alpha: bool,
    ispe_index: u8,
    color_av1c_index: u8,
    color_pixi_index: u8,
    colr_index: Option<u8>,
    alpha_indices: Option<(u8, u8, u8)>,
    rotation_index: Option<u8>,
    mirror_index: Option<u8>,
    color_assoc_count: u8,
    meta_size: u32,
    iloc_size: u32,
    iinf_size: u32,
    iref_size: u32,
    iprp_size: u32,
    ipco_size: u32,
    ipma_size: u32,
    alpha_offset: u32,
    color_offset: u32,
    mdat_size: u32,
}

/// Builder for a single AVIF still image. Defaults match
/// [`serialize_to_vec`]: sequence profile 1, no chroma subsampling, full
/// colour range, BT.709 primaries, sRGB transfer and BT.601 matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Aviffy {
    seq_profile: u8,
    flags: u8,
    color_primaries: ColorPrimaries,
    transfer_characteristics: TransferCharacteristics,
    matrix_coefficients: MatrixCoefficients,
    rotation: Option<u8>,
}

impl Aviffy {
    /// Create a builder with the default configuration.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            seq_profile: 1,
            flags: FLAG_FULL_COLOR_RANGE,
            color_primaries: ColorPrimaries::Bt709,
            transfer_characteristics: TransferCharacteristics::Srgb,
            matrix_coefficients: MatrixCoefficients::Bt601,
            rotation: None,
        }
    }

    /// Set the AV1 sequence profile. A bit depth of 12 forces profile 2.
    pub fn set_seq_profile(&mut self, seq_profile: u8) -> &mut Self {
        self.seq_profile = seq_profile;
        self
    }

    fn has_flag(&self, flag: u8) -> bool {
        self.flags & flag != 0
    }

    fn set_flag(&mut self, flag: u8, on: bool) {
        if on {
            self.flags |= flag;
        } else {
            self.flags &= !flag;
        }
    }

    /// Set chroma subsampling as `(subsample_x, subsample_y)`.
    pub fn set_chroma_subsampling(&mut self, subsampling: (bool, bool)) -> &mut Self {
        self.set_flag(FLAG_SUBSAMPLE_X, subsampling.0);
        self.set_flag(FLAG_SUBSAMPLE_Y, subsampling.1);
        self
    }

    /// Set whether the colour item is monochrome (signalled in `av1C`).
    pub fn set_monochrome(&mut self, monochrome: bool) -> &mut Self {
        self.set_flag(FLAG_MONOCHROME, monochrome);
        self
    }

    /// Set whether the colour is full range (signalled in `colr`).
    pub fn set_full_color_range(&mut self, full_color_range: bool) -> &mut Self {
        self.set_flag(FLAG_FULL_COLOR_RANGE, full_color_range);
        self
    }

    /// Set the H.273 colour primaries written into `colr`.
    pub fn set_color_primaries(&mut self, primaries: ColorPrimaries) -> &mut Self {
        self.color_primaries = primaries;
        self
    }

    /// Set the H.273 transfer characteristics written into `colr`.
    pub fn set_transfer_characteristics(&mut self, transfer: TransferCharacteristics) -> &mut Self {
        self.transfer_characteristics = transfer;
        self
    }

    /// Set the H.273 matrix coefficients written into `colr`.
    pub fn set_matrix_coefficients(&mut self, matrix: MatrixCoefficients) -> &mut Self {
        self.matrix_coefficients = matrix;
        self
    }

    /// Set whether an alpha item is premultiplied (adds a `prem`
    /// reference from the colour item to the alpha item).
    pub fn set_premultiplied_alpha(&mut self, premultiplied: bool) -> &mut Self {
        self.set_flag(FLAG_PREMULTIPLIED_ALPHA, premultiplied);
        self
    }

    /// Set the quarter-turn rotation angle (masked to two bits) emitted as
    /// an `irot` property. No `irot` property is emitted unless this is set.
    pub fn set_rotation(&mut self, angle: u8) -> &mut Self {
        self.rotation = Some(angle);
        self
    }

    /// Set whether a mirror (`imir`, vertical axis) property is emitted.
    pub fn set_mirror(&mut self, mirror: bool) -> &mut Self {
        self.set_flag(FLAG_MIRROR, mirror);
        self
    }

    /// Write the complete AVIF file to `out`.
    ///
    /// `out` must be positioned at the start of the file (for example an
    /// empty or cleared buffer): the `iloc` offsets are absolute file
    /// offsets counted from the first byte written here. `color` is the
    /// encoded AV1 colour item and `alpha`, when present, is the encoded
    /// monochrome alpha item. Validation runs before any byte is written,
    /// so a rejected call leaves `out` untouched.
    ///
    /// # Errors
    ///
    /// Returns [`io::ErrorKind::InvalidInput`] when `depth` is not 8, 10
    /// or 12, when `width` or `height` is zero, when a payload or offset
    /// does not fit the 32-bit box fields, or the underlying writer errors.
    pub fn write<W: Write>(
        &self,
        out: &mut W,
        color: &[u8],
        alpha: Option<&[u8]>,
        width: u32,
        height: u32,
        depth: u8,
    ) -> io::Result<()> {
        let depth_bits = match depth {
            8 => 0x00_u8,
            10 => 0x40,
            12 => 0x60,
            _ => return Err(invalid_input("depth must be 8/10/12")),
        };
        if width == 0 || height == 0 {
            return Err(invalid_input("missing width/height"));
        }

        let color_len = u32::try_from(color.len())
            .map_err(|_| invalid_input("payload too large for u32 box fields"))?;
        let alpha_len = match alpha {
            Some(data) => u32::try_from(data.len())
                .map_err(|_| invalid_input("payload too large for u32 box fields"))?,
            None => 0,
        };
        let has_alpha = alpha.is_some();
        let layout = self.layout(color_len, alpha_len, has_alpha)?;
        self.write_header_boxes(out, &layout, alpha_len, color_len)?;
        self.write_properties(out, &layout, width, height, depth, depth_bits)?;

        write_box_header(out, layout.mdat_size, *b"mdat")?;
        if let Some(alpha_data) = alpha {
            out.write_all(alpha_data)?;
        }
        out.write_all(color)
    }

    fn layout(&self, color_len: u32, alpha_len: u32, has_alpha: bool) -> io::Result<Layout> {
        let item_count: u16 = if has_alpha { 2 } else { 1 };
        // The `colr` box is omitted only for the exact default colour
        // description; every other combination must signal `nclx`.
        let needs_colr = !(self.color_primaries == ColorPrimaries::Bt709
            && self.transfer_characteristics == TransferCharacteristics::Srgb
            && self.matrix_coefficients == MatrixCoefficients::Bt601
            && self.has_flag(FLAG_FULL_COLOR_RANGE));

        // Property indices are assigned in `ipco` emission order.
        let ispe_index = 1_u8;
        let color_av1c_index = 2_u8;
        let color_pixi_index = 3_u8;
        let colr_index = needs_colr.then_some(4_u8);
        let alpha_base = if needs_colr { 5_u8 } else { 4_u8 };
        let alpha_indices = has_alpha.then_some((alpha_base, alpha_base + 1, alpha_base + 2));
        let after_alpha = alpha_base + if has_alpha { 3 } else { 0 };
        let rotation_index = self.rotation.is_some().then_some(after_alpha);
        let mirror_index = self
            .has_flag(FLAG_MIRROR)
            .then_some(after_alpha + u8::from(rotation_index.is_some()));

        // All structural sizes are small constants plus the item count, so
        // they are computed directly in `u32` box-field units.
        let iloc_size = 16 + 14 * u32::from(item_count);
        let iinf_size = 14 + INFE_SIZE * u32::from(item_count);
        let mut iref_size = 0_u32;
        if has_alpha {
            iref_size = 12 + REFERENCE_SIZE;
            if self.has_flag(FLAG_PREMULTIPLIED_ALPHA) {
                iref_size += REFERENCE_SIZE;
            }
        }
        let color_assoc_count: u8 = 3
            + u8::from(colr_index.is_some())
            + u8::from(rotation_index.is_some())
            + u8::from(mirror_index.is_some());
        // The alpha entry lists four associations (`ispe`, `av1C`, `auxC`,
        // `pixi`); like the colour entry it is item id + count + associations.
        let ipma_entry_size = 3 + u32::from(color_assoc_count) + if has_alpha { 3 + 4 } else { 0 };
        let ipma_size = 8 + 4 + 4 + ipma_entry_size;
        let mut ipco_size = 8 + ISPE_SIZE + AV1C_SIZE + COLOR_PIXI_SIZE;
        if needs_colr {
            ipco_size += COLR_SIZE;
        }
        if has_alpha {
            ipco_size += AV1C_SIZE + ALPHA_PIXI_SIZE + AUXC_SIZE;
        }
        if rotation_index.is_some() {
            ipco_size += ROTATION_MIRROR_SIZE;
        }
        if mirror_index.is_some() {
            ipco_size += ROTATION_MIRROR_SIZE;
        }
        let iprp_size = 8 + ipco_size + ipma_size;
        let mut meta_size = 8 + 4 + HDLR_SIZE + PITM_SIZE + iloc_size + iinf_size;
        meta_size += iref_size + iprp_size;
        let alpha_offset = FTYP_SIZE + meta_size + 8;
        let color_offset = alpha_offset
            .checked_add(alpha_len)
            .ok_or_else(|| invalid_input("payload too large for u32 box fields"))?;
        let mdat_size = 8_u32
            .checked_add(alpha_len)
            .and_then(|size| size.checked_add(color_len))
            .ok_or_else(|| invalid_input("payload too large for u32 box fields"))?;

        Ok(Layout {
            item_count,
            needs_colr,
            has_alpha,
            ispe_index,
            color_av1c_index,
            color_pixi_index,
            colr_index,
            alpha_indices,
            rotation_index,
            mirror_index,
            color_assoc_count,
            meta_size,
            iloc_size,
            iinf_size,
            iref_size,
            iprp_size,
            ipco_size,
            ipma_size,
            alpha_offset,
            color_offset,
            mdat_size,
        })
    }

    fn write_header_boxes<W: Write>(
        &self,
        out: &mut W,
        layout: &Layout,
        alpha_len: u32,
        color_len: u32,
    ) -> io::Result<()> {
        write_box_header(out, FTYP_SIZE, *b"ftyp")?;
        out.write_all(b"avif")?;
        write_u32(out, 0)?;
        out.write_all(b"mif1miaf")?;

        write_box_header(out, layout.meta_size, *b"meta")?;
        out.write_all(&[0_u8; 4])?;

        write_box_header(out, HDLR_SIZE, *b"hdlr")?;
        out.write_all(&[0_u8; 4])?;
        write_u32(out, 0)?;
        out.write_all(b"pict")?;
        out.write_all(&[0_u8; 12])?;
        out.write_all(&[0_u8])?;

        write_box_header(out, PITM_SIZE, *b"pitm")?;
        out.write_all(&[0_u8; 4])?;
        write_u16(out, 1)?;

        write_box_header(out, layout.iloc_size, *b"iloc")?;
        out.write_all(&[0_u8; 4])?;
        out.write_all(&[0x44, 0x00])?;
        write_u16(out, layout.item_count)?;
        if layout.has_alpha {
            write_iloc_entry(out, 2, layout.alpha_offset, alpha_len)?;
        }
        write_iloc_entry(out, 1, layout.color_offset, color_len)?;

        write_box_header(out, layout.iinf_size, *b"iinf")?;
        out.write_all(&[0_u8; 4])?;
        write_u16(out, layout.item_count)?;
        write_infe(out, 1)?;
        if layout.has_alpha {
            write_infe(out, 2)?;
        }

        if layout.has_alpha {
            write_box_header(out, layout.iref_size, *b"iref")?;
            out.write_all(&[0_u8; 4])?;
            write_box_header(out, REFERENCE_SIZE, *b"auxl")?;
            write_u16(out, 2)?;
            write_u16(out, 1)?;
            write_u16(out, 1)?;
            if self.has_flag(FLAG_PREMULTIPLIED_ALPHA) {
                write_box_header(out, REFERENCE_SIZE, *b"prem")?;
                write_u16(out, 1)?;
                write_u16(out, 1)?;
                write_u16(out, 2)?;
            }
        }
        Ok(())
    }

    fn write_properties<W: Write>(
        &self,
        out: &mut W,
        layout: &Layout,
        width: u32,
        height: u32,
        depth: u8,
        depth_bits: u8,
    ) -> io::Result<()> {
        write_box_header(out, layout.iprp_size, *b"iprp")?;
        write_box_header(out, layout.ipco_size, *b"ipco")?;

        write_box_header(out, ISPE_SIZE, *b"ispe")?;
        out.write_all(&[0_u8; 4])?;
        write_u32(out, width)?;
        write_u32(out, height)?;

        let effective_profile = if depth == 12 { 2 } else { self.seq_profile };
        write_box_header(out, AV1C_SIZE, *b"av1C")?;
        out.write_all(&av1c_payload(
            effective_profile,
            depth_bits,
            self.has_flag(FLAG_MONOCHROME),
            self.has_flag(FLAG_SUBSAMPLE_X),
            self.has_flag(FLAG_SUBSAMPLE_Y),
        ))?;

        write_box_header(out, COLOR_PIXI_SIZE, *b"pixi")?;
        out.write_all(&[0_u8; 4])?;
        out.write_all(&[3, depth, depth, depth])?;

        if layout.needs_colr {
            write_box_header(out, COLR_SIZE, *b"colr")?;
            out.write_all(b"nclx")?;
            write_u16(out, self.color_primaries.value())?;
            write_u16(out, self.transfer_characteristics.value())?;
            write_u16(out, self.matrix_coefficients.value())?;
            out.write_all(&[u8::from(self.has_flag(FLAG_FULL_COLOR_RANGE)) << 7])?;
        }

        if layout.has_alpha {
            let alpha_profile = if depth == 12 { 2 } else { 0 };
            write_box_header(out, AV1C_SIZE, *b"av1C")?;
            out.write_all(&av1c_payload(alpha_profile, depth_bits, true, true, true))?;

            write_box_header(out, ALPHA_PIXI_SIZE, *b"pixi")?;
            out.write_all(&[0_u8; 4])?;
            out.write_all(&[1, depth])?;

            write_box_header(out, AUXC_SIZE, *b"auxC")?;
            out.write_all(&[0_u8; 4])?;
            out.write_all(AUX_ALPHA_URN)?;
        }

        if let Some(angle) = self.rotation {
            write_box_header(out, ROTATION_MIRROR_SIZE, *b"irot")?;
            out.write_all(&[angle & 0x03])?;
        }
        if layout.mirror_index.is_some() {
            write_box_header(out, ROTATION_MIRROR_SIZE, *b"imir")?;
            out.write_all(&[0_u8])?;
        }

        write_box_header(out, layout.ipma_size, *b"ipma")?;
        out.write_all(&[0_u8; 4])?;
        write_u32(out, u32::from(layout.item_count))?;
        write_u16(out, 1)?;
        out.write_all(&[layout.color_assoc_count])?;
        // Only the `av1C` association carries the essential flag; `ispe`
        // and `pixi` are plain associations.
        out.write_all(&[layout.ispe_index])?;
        out.write_all(&[0x80 | layout.color_av1c_index])?;
        out.write_all(&[layout.color_pixi_index])?;
        if let Some(index) = layout.colr_index {
            out.write_all(&[index])?;
        }
        // `irot`/`imir` are transformative properties: a reader that does not
        // understand them would show a wrong orientation, so they are marked
        // essential (MIAF 7.3). `colr` above stays a plain association.
        if let Some(index) = layout.rotation_index {
            out.write_all(&[0x80 | index])?;
        }
        if let Some(index) = layout.mirror_index {
            out.write_all(&[0x80 | index])?;
        }
        if let Some((alpha_av1c_index, alpha_pixi_index, auxc_index)) = layout.alpha_indices {
            write_u16(out, 2)?;
            out.write_all(&[4_u8])?;
            out.write_all(&[layout.ispe_index])?;
            out.write_all(&[0x80 | alpha_av1c_index])?;
            out.write_all(&[auxc_index])?;
            out.write_all(&[alpha_pixi_index])?;
        }
        Ok(())
    }
}

impl Default for Aviffy {
    fn default() -> Self {
        Self::new()
    }
}

/// Serialize with [`Aviffy::new`]'s default configuration into a new vector.
///
/// The upstream crate this replaces unwrapped the write result and panicked
/// on invalid input. Workspace lints forbid `unwrap`/`panic` here, and
/// validation runs before any byte is written, so on error this function
/// returns the still-empty vector instead. Callers always pass depth 8 and
/// non-zero dimensions.
#[must_use]
pub fn serialize_to_vec(
    color: &[u8],
    alpha: Option<&[u8]>,
    width: u32,
    height: u32,
    depth: u8,
) -> Vec<u8> {
    let mut out = Vec::new();
    let aviffy = Aviffy::new();
    match aviffy.write(&mut out, color, alpha, width, height, depth) {
        Ok(()) | Err(_) => out,
    }
}

fn invalid_input(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn write_box_header<W: Write>(out: &mut W, size: u32, kind: [u8; 4]) -> io::Result<()> {
    write_u32(out, size)?;
    out.write_all(&kind)
}

fn write_u16<W: Write>(out: &mut W, value: u16) -> io::Result<()> {
    out.write_all(&value.to_be_bytes())
}

fn write_u32<W: Write>(out: &mut W, value: u32) -> io::Result<()> {
    out.write_all(&value.to_be_bytes())
}

fn write_iloc_entry<W: Write>(
    out: &mut W,
    item_id: u16,
    offset: u32,
    length: u32,
) -> io::Result<()> {
    write_u16(out, item_id)?;
    write_u16(out, 0)?;
    write_u16(out, 1)?;
    write_u32(out, offset)?;
    write_u32(out, length)
}

fn write_infe<W: Write>(out: &mut W, item_id: u16) -> io::Result<()> {
    write_box_header(out, INFE_SIZE, *b"infe")?;
    out.write_all(&[2, 0, 0, 0])?;
    write_u16(out, item_id)?;
    write_u16(out, 0)?;
    out.write_all(ITEM_TYPE_AV01)?;
    out.write_all(&[0_u8])
}

fn av1c_payload(
    profile: u8,
    depth_bits: u8,
    monochrome: bool,
    subsample_x: bool,
    subsample_y: bool,
) -> [u8; 4] {
    [
        0x81,
        ((profile & 0x07) << 5) | 0x1f,
        depth_bits
            | (u8::from(monochrome) << 4)
            | (u8::from(subsample_x) << 3)
            | (u8::from(subsample_y) << 2),
        0,
    ]
}

#[cfg(test)]
mod tests {
    use super::constants::{ColorPrimaries, MatrixCoefficients, TransferCharacteristics};
    use super::{Aviffy, serialize_to_vec};
    use std::io;

    fn color_data() -> Vec<u8> {
        (0_u8..32).collect()
    }

    fn alpha_data() -> Vec<u8> {
        (100_u8..132).collect()
    }

    fn nibble(ascii: u8) -> u8 {
        match ascii {
            b'0'..=b'9' => ascii - b'0',
            b'a'..=b'f' => ascii - b'a' + 10,
            // The literals below are known-good lowercase hex.
            _ => 0,
        }
    }

    fn hex_bytes(hex: &str) -> Vec<u8> {
        hex.as_bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| (nibble(pair[0]) << 4) | nibble(pair[1]))
            .collect()
    }

    fn render(
        aviffy: &Aviffy,
        alpha: Option<&[u8]>,
        width: u32,
        height: u32,
        depth: u8,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        match aviffy.write(&mut out, &color_data(), alpha, width, height, depth) {
            Ok(()) => out,
            Err(_) => Vec::new(),
        }
    }

    fn pipeline_aviffy(seq_profile: u8, subsampled: (bool, bool)) -> Aviffy {
        let mut aviffy = Aviffy::new();
        aviffy
            .set_seq_profile(seq_profile)
            .set_chroma_subsampling(subsampled)
            .set_monochrome(false)
            .set_full_color_range(true)
            .set_color_primaries(ColorPrimaries::Bt709)
            .set_transfer_characteristics(TransferCharacteristics::Srgb)
            .set_matrix_coefficients(MatrixCoefficients::Bt601);
        aviffy
    }

    const VEC_NOALPHA_HEX: &str = "000000186674797061766966000000006d6966316d696166000000d26d657461000000000000002168646c72000000000000000070696374000000000000000000000000000000000e7069746d0000000000010000001e696c6f630000000044000001000100000001000000f2000000200000002369696e6600000000000100000015696e6665020000000001000061763031000000005669707270000000386970636f00000014697370650000000000000010000000080000000c61763143813f0000000000107069786900000000030808080000001669706d610000000000000001000103018203000000286d646174000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
    const VEC_ALPHA_HEX: &str = "000000186674797061766966000000006d6966316d696166000001686d657461000000000000002168646c72000000000000000070696374000000000000000000000000000000000e7069746d0000000000010000002c696c6f6300000000440000020002000000010000018800000020000100000001000001a8000000200000003869696e6600000000000200000015696e66650200000000010000617630310000000015696e6665020000000002000061763031000000001a69726566000000000000000e6175786c000200010001000000af697072700000008a6970636f00000014697370650000000000000010000000080000000c61763143813f0000000000107069786900000000030808080000000c61763143811f1c000000000e7069786900000000010800000038617578430000000075726e3a6d7065673a6d706567423a636963703a73797374656d733a617578696c696172793a616c706861000000001d69706d61000000000000000200010301820300020401840605000000486d6461746465666768696a6b6c6d6e6f707172737475767778797a7b7c7d7e7f80818283000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
    const PIPE420_NOALPHA_HEX: &str = "000000186674797061766966000000006d6966316d696166000000d26d657461000000000000002168646c72000000000000000070696374000000000000000000000000000000000e7069746d0000000000010000001e696c6f630000000044000001000100000001000000f2000000200000002369696e6600000000000100000015696e6665020000000001000061763031000000005669707270000000386970636f00000014697370650000000000000010000000080000000c61763143811f0c00000000107069786900000000030808080000001669706d610000000000000001000103018203000000286d646174000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
    const PIPE420_ALPHA_HEX: &str = "000000186674797061766966000000006d6966316d696166000001686d657461000000000000002168646c72000000000000000070696374000000000000000000000000000000000e7069746d0000000000010000002c696c6f6300000000440000020002000000010000018800000020000100000001000001a8000000200000003869696e6600000000000200000015696e66650200000000010000617630310000000015696e6665020000000002000061763031000000001a69726566000000000000000e6175786c000200010001000000af697072700000008a6970636f00000014697370650000000000000010000000080000000c61763143811f0c00000000107069786900000000030808080000000c61763143811f1c000000000e7069786900000000010800000038617578430000000075726e3a6d7065673a6d706567423a636963703a73797374656d733a617578696c696172793a616c706861000000001d69706d61000000000000000200010301820300020401840605000000486d6461746465666768696a6b6c6d6e6f707172737475767778797a7b7c7d7e7f80818283000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
    const PIPE444_NOALPHA_HEX: &str = "000000186674797061766966000000006d6966316d696166000000d26d657461000000000000002168646c72000000000000000070696374000000000000000000000000000000000e7069746d0000000000010000001e696c6f630000000044000001000100000001000000f2000000200000002369696e6600000000000100000015696e6665020000000001000061763031000000005669707270000000386970636f00000014697370650000000000000011000000090000000c61763143813f0000000000107069786900000000030808080000001669706d610000000000000001000103018203000000286d646174000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
    const LIMITED_ALPHA_HEX: &str = "000000186674797061766966000000006d6966316d6961660000017c6d657461000000000000002168646c72000000000000000070696374000000000000000000000000000000000e7069746d0000000000010000002c696c6f6300000000440000020002000000010000019c00000020000100000001000001bc000000200000003869696e6600000000000200000015696e66650200000000010000617630310000000015696e6665020000000002000061763031000000001a69726566000000000000000e6175786c000200010001000000c3697072700000009d6970636f00000014697370650000000000000010000000080000000c61763143813f00000000001070697869000000000308080800000013636f6c726e636c780001000d0006000000000c61763143811f1c000000000e7069786900000000010800000038617578430000000075726e3a6d7065673a6d706567423a636963703a73797374656d733a617578696c696172793a616c706861000000001e69706d6100000000000000020001040182030400020401850706000000486d6461746465666768696a6b6c6d6e6f707172737475767778797a7b7c7d7e7f80818283000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
    const PREMULT_ALPHA_HEX: &str = "000000186674797061766966000000006d6966316d696166000001766d657461000000000000002168646c72000000000000000070696374000000000000000000000000000000000e7069746d0000000000010000002c696c6f6300000000440000020002000000010000019600000020000100000001000001b6000000200000003869696e6600000000000200000015696e66650200000000010000617630310000000015696e6665020000000002000061763031000000002869726566000000000000000e6175786c0002000100010000000e7072656d000100010002000000af697072700000008a6970636f00000014697370650000000000000010000000080000000c61763143813f0000000000107069786900000000030808080000000c61763143811f1c000000000e7069786900000000010800000038617578430000000075726e3a6d7065673a6d706567423a636963703a73797374656d733a617578696c696172793a616c706861000000001d69706d61000000000000000200010301820300020401840605000000486d6461746465666768696a6b6c6d6e6f707172737475767778797a7b7c7d7e7f80818283000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
    const P0_DEPTH12_HEX: &str = "000000186674797061766966000000006d6966316d696166000000d26d657461000000000000002168646c72000000000000000070696374000000000000000000000000000000000e7069746d0000000000010000001e696c6f630000000044000001000100000001000000f2000000200000002369696e6600000000000100000015696e6665020000000001000061763031000000005669707270000000386970636f00000014697370650000000000000010000000080000000c61763143815f6000000000107069786900000000030c0c0c0000001669706d610000000000000001000103018203000000286d646174000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";

    #[test]
    fn vec_noalpha() {
        let actual = serialize_to_vec(&color_data(), None, 16, 8, 8);
        assert_eq!(actual, hex_bytes(VEC_NOALPHA_HEX));
    }

    #[test]
    fn vec_alpha() {
        let actual = serialize_to_vec(&color_data(), Some(&alpha_data()), 16, 8, 8);
        assert_eq!(actual, hex_bytes(VEC_ALPHA_HEX));
    }

    #[test]
    fn pipe420_noalpha() {
        let aviffy = pipeline_aviffy(0, (true, true));
        let actual = render(&aviffy, None, 16, 8, 8);
        assert_eq!(actual, hex_bytes(PIPE420_NOALPHA_HEX));
    }

    #[test]
    fn pipe420_alpha() {
        let aviffy = pipeline_aviffy(0, (true, true));
        let actual = render(&aviffy, Some(&alpha_data()), 16, 8, 8);
        assert_eq!(actual, hex_bytes(PIPE420_ALPHA_HEX));
    }

    #[test]
    fn pipe444_noalpha() {
        let aviffy = pipeline_aviffy(1, (false, false));
        let actual = render(&aviffy, None, 17, 9, 8);
        assert_eq!(actual, hex_bytes(PIPE444_NOALPHA_HEX));
    }

    #[test]
    fn limited_alpha() {
        let mut aviffy = Aviffy::new();
        aviffy.set_full_color_range(false);
        let actual = render(&aviffy, Some(&alpha_data()), 16, 8, 8);
        assert_eq!(actual, hex_bytes(LIMITED_ALPHA_HEX));
    }

    #[test]
    fn premult_alpha() {
        let mut aviffy = Aviffy::new();
        aviffy.set_premultiplied_alpha(true);
        let actual = render(&aviffy, Some(&alpha_data()), 16, 8, 8);
        assert_eq!(actual, hex_bytes(PREMULT_ALPHA_HEX));
    }

    #[test]
    fn p0_depth12() {
        let mut aviffy = Aviffy::new();
        aviffy.set_seq_profile(0);
        let actual = render(&aviffy, None, 16, 8, 12);
        assert_eq!(actual, hex_bytes(P0_DEPTH12_HEX));
    }

    #[test]
    fn rotation_and_mirror_append_properties() {
        let mut plain = Aviffy::new();
        plain.set_full_color_range(false);
        let base = render(&plain, Some(&alpha_data()), 16, 8, 8);

        let mut rotated = Aviffy::new();
        rotated
            .set_full_color_range(false)
            .set_rotation(1)
            .set_mirror(true);
        let actual = render(&rotated, Some(&alpha_data()), 16, 8, 8);

        // Two extra 9-byte properties plus two extra `ipma` associations.
        assert_eq!(actual.len(), base.len() + 20);
        assert!(actual.windows(4).any(|window| window == b"irot"));
        assert!(actual.windows(4).any(|window| window == b"imir"));
        // With `colr` and alpha present `irot`/`imir` are properties 8 and 9,
        // and both associations carry the essential bit (`0x80 | index`).
        assert!(actual.windows(2).any(|window| window == [0x88, 0x89]));
    }

    #[test]
    fn invalid_depth_writes_nothing() {
        let aviffy = Aviffy::new();
        let mut out = Vec::new();
        let result = aviffy.write(&mut out, &color_data(), None, 16, 8, 9);
        assert!(matches!(
            result,
            Err(ref error)
                if error.kind() == io::ErrorKind::InvalidInput
                    && error.to_string() == "depth must be 8/10/12"
        ));
        assert_eq!(out, Vec::<u8>::new());
        assert_eq!(
            serialize_to_vec(&color_data(), None, 16, 8, 9),
            Vec::<u8>::new()
        );
    }

    #[test]
    fn zero_dimensions_write_nothing() {
        let aviffy = Aviffy::new();
        for (width, height) in [(0, 8), (16, 0)] {
            let mut out = Vec::new();
            let result = aviffy.write(&mut out, &color_data(), None, width, height, 8);
            assert!(matches!(
                result,
                Err(ref error)
                    if error.kind() == io::ErrorKind::InvalidInput
                        && error.to_string() == "missing width/height"
            ));
            assert_eq!(out, Vec::<u8>::new());
        }
    }
}
