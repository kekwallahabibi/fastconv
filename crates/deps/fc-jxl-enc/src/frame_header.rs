//! Frame header writer (ISO/IEC 18181-1 Annex A).

use crate::bit_writer::{BitWriter, U2s, f32_to_f16, pack_signed};
use crate::error::{EncodeError, Result};
use crate::headers::{ImageMetadata, SizeHeader};

/// Frame type discriminant (`frame_type`, 2 bits).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameType {
    Regular = 0,
    Lf = 1,
    ReferenceOnly = 2,
    SkipProgressive = 3,
}

/// Frame coding mode discriminant (`encoding`, 1 bit).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameEncoding {
    VarDct = 0,
    Modular = 1,
}

/// Blending mode for multi-frame / alpha compositing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlendingMode {
    Replace = 0,
    Add = 1,
    Blend = 2,
    AlphaWeightedAdd = 3,
    Mul = 4,
}

/// Per-channel blending header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlendingInfo {
    pub mode: BlendingMode,
    pub alpha_channel: u32,
    pub clamp: bool,
    pub source: u32,
}

impl Default for BlendingInfo {
    fn default() -> Self {
        Self {
            mode: BlendingMode::Replace,
            alpha_channel: 0,
            clamp: false,
            source: 0,
        }
    }
}

impl BlendingInfo {
    fn write(self, bw: &mut BitWriter, num_ec: u32, full_frame: bool) -> Result<()> {
        bw.write_u2s(
            self.mode as u32,
            &[
                U2s::Val(0),
                U2s::Val(1),
                U2s::Val(2),
                U2s::BitsOffset { n: 2, off: 3 },
            ],
        )?;
        let needs_alpha = num_ec > 0
            && matches!(
                self.mode,
                BlendingMode::Blend | BlendingMode::AlphaWeightedAdd
            );
        if needs_alpha {
            bw.write_u2s(
                self.alpha_channel,
                &[
                    U2s::Val(0),
                    U2s::Val(1),
                    U2s::Val(2),
                    U2s::BitsOffset { n: 3, off: 3 },
                ],
            )?;
        }
        if needs_alpha || self.mode == BlendingMode::Mul {
            bw.write_bool(self.clamp);
        }
        if !(full_frame && self.mode == BlendingMode::Replace) {
            bw.write_u2s(
                self.source,
                &[U2s::Val(0), U2s::Val(1), U2s::Val(2), U2s::Val(3)],
            )?;
        }
        bw.check()
    }
}

/// Restoration filter settings (Gaborish and edge-preserving filter).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RestorationFilter {
    pub gab: bool,
    pub epf_iters: u32,
    pub epf_sigma_for_modular: f32,
}

impl RestorationFilter {
    /// Spec default restoration filter (Gaborish on, 2 EPF iterations).
    #[must_use]
    pub const fn vardct_default() -> Self {
        Self {
            gab: true,
            epf_iters: 2,
            epf_sigma_for_modular: 1.0,
        }
    }

    /// Filters disabled (standard for lossless Modular frames).
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            gab: false,
            epf_iters: 0,
            epf_sigma_for_modular: 1.0,
        }
    }

    fn is_all_default(self) -> bool {
        self.gab && self.epf_iters == 2 && self.epf_sigma_for_modular.to_bits() == 1.0f32.to_bits()
    }

    fn write(self, bw: &mut BitWriter, encoding: FrameEncoding) -> Result<()> {
        if self.epf_iters > 3 {
            return Err(EncodeError::UnrepresentableValue("epf_iters"));
        }
        if encoding == FrameEncoding::Modular
            && self.epf_iters > 0
            && !self.is_all_default()
            && !(self.epf_sigma_for_modular.is_finite()
                && self.epf_sigma_for_modular > 0.0
                && f32_to_f16(self.epf_sigma_for_modular).is_ok_and(|b| b != 0))
        {
            return Err(EncodeError::UnrepresentableValue("epf_sigma_for_modular"));
        }
        if self.is_all_default() {
            bw.write_bool(true);
            return bw.check();
        }
        bw.write_bool(false); // all_default
        bw.write_bool(self.gab);
        if self.gab {
            bw.write_bool(false); // custom_gab
        }
        bw.write_bits(u64::from(self.epf_iters), 2);
        if self.epf_iters > 0 {
            if encoding == FrameEncoding::VarDct {
                bw.write_bool(false); // custom_epf_sharp_lut
            }
            bw.write_bool(false); // custom_epf_channel_scale
            bw.write_bool(false); // custom_epf_sigma
            if encoding == FrameEncoding::Modular {
                bw.write_f16(self.epf_sigma_for_modular)?;
            }
        }
        bw.write_u64_varlen(0); // extensions
        bw.check()
    }
}

/// Frame header configuration.
#[derive(Clone, Debug, PartialEq)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "fields map one-to-one onto ISO/IEC 18181-1 FrameHeader syntax flags"
)]
pub struct FrameHeader {
    pub frame_type: FrameType,
    pub encoding: FrameEncoding,
    pub flags: u64,
    pub group_size_shift: u32,
    pub x_qm_scale: u32,
    pub b_qm_scale: u32,
    pub duration: u32,
    pub is_last: bool,
    pub save_as_reference: u32,
    pub save_before_ct: bool,
    pub blending_info: BlendingInfo,
    pub name: String,
    pub restoration: RestorationFilter,
}

impl FrameHeader {
    /// Single-frame lossless Modular header (filters disabled, 256x256 groups).
    #[must_use]
    pub fn modular_still() -> Self {
        Self {
            frame_type: FrameType::Regular,
            encoding: FrameEncoding::Modular,
            flags: 0,
            group_size_shift: 1,
            x_qm_scale: 3,
            b_qm_scale: 2,
            duration: 0,
            is_last: true,
            save_as_reference: 0,
            save_before_ct: false,
            blending_info: BlendingInfo::default(),
            name: String::new(),
            restoration: RestorationFilter::disabled(),
        }
    }

    /// Single-frame `VarDCT` header with configurable restoration filter.
    #[must_use]
    pub fn vardct_still(restoration: RestorationFilter) -> Self {
        Self {
            frame_type: FrameType::Regular,
            encoding: FrameEncoding::VarDct,
            flags: 0,
            group_size_shift: 1,
            x_qm_scale: 3,
            b_qm_scale: 2,
            duration: 0,
            is_last: true,
            save_as_reference: 0,
            save_before_ct: false,
            blending_info: BlendingInfo::default(),
            name: String::new(),
            restoration,
        }
    }

    /// Frame group dimension in pixels (`256` when `group_size_shift == 1`).
    #[must_use]
    pub const fn group_dim(&self) -> usize {
        1usize << (7 + self.group_size_shift as usize)
    }

    /// Number of groups covering `image_size`.
    #[must_use]
    pub const fn size_groups(&self, image_size: SizeHeader) -> (usize, usize) {
        let gd = self.group_dim();
        (
            (image_size.width as usize).div_ceil(gd),
            (image_size.height as usize).div_ceil(gd),
        )
    }

    /// Number of LF groups covering `image_size` (in 8x8 blocks).
    #[must_use]
    pub const fn size_lf_groups(&self, image_size: SizeHeader) -> (usize, usize) {
        let gd = self.group_dim();
        let bw = (image_size.width as usize).div_ceil(8);
        let bh = (image_size.height as usize).div_ceil(8);
        (bw.div_ceil(gd), bh.div_ceil(gd))
    }

    /// Number of TOC entries for a single-pass frame.
    #[must_use]
    pub const fn num_toc_entries(&self, image_size: SizeHeader) -> usize {
        let (gx, gy) = self.size_groups(image_size);
        let (lx, ly) = self.size_lf_groups(image_size);
        let num_groups = gx.saturating_mul(gy);
        let num_lf_groups = lx.saturating_mul(ly);
        if num_groups == 1 {
            1
        } else {
            2usize
                .saturating_add(num_lf_groups)
                .saturating_add(num_groups)
        }
    }

    fn is_all_default(&self, metadata: &ImageMetadata) -> bool {
        self.frame_type == FrameType::Regular
            && self.encoding == FrameEncoding::VarDct
            && self.flags == 0
            && self.x_qm_scale == 3
            && self.b_qm_scale == 2
            && self.duration == 0
            && self.is_last
            && self.save_as_reference == 0
            && self.blending_info == BlendingInfo::default()
            && self.name.is_empty()
            && self.restoration.is_all_default()
            && metadata.animation.is_none()
    }

    /// Byte-aligns the writer and serializes this `FrameHeader`.
    ///
    /// # Errors
    /// Returns [`EncodeError`] on unrepresentable field values or writer limits.
    pub fn write(&self, metadata: &ImageMetadata, bw: &mut BitWriter) -> Result<()> {
        self.validate(metadata)?;
        bw.zero_pad_to_byte();
        if self.is_all_default(metadata) {
            bw.write_bool(true);
            return bw.check();
        }
        let num_ec = u32::try_from(metadata.extra_channels.len())
            .map_err(|_| EncodeError::UnrepresentableValue("extra channel count"))?;
        bw.write_bool(false); // all_default
        bw.write_bits(self.frame_type as u64, 2);
        bw.write_bits(self.encoding as u64, 1);
        bw.write_u64_varlen(self.flags);
        if !metadata.xyb_encoded {
            bw.write_bool(false); // do_ycbcr
        }
        // upsampling = 1
        bw.write_u2s(1, &[U2s::Val(1), U2s::Val(2), U2s::Val(4), U2s::Val(8)])?;
        for _ in &metadata.extra_channels {
            bw.write_u2s(1, &[U2s::Val(1), U2s::Val(2), U2s::Val(4), U2s::Val(8)])?;
        }
        if self.encoding == FrameEncoding::Modular {
            bw.write_bits(u64::from(self.group_size_shift), 2);
        }
        if self.encoding == FrameEncoding::VarDct && metadata.xyb_encoded {
            bw.write_bits(u64::from(self.x_qm_scale), 3);
            bw.write_bits(u64::from(self.b_qm_scale), 3);
        }
        if self.frame_type != FrameType::ReferenceOnly {
            // passes.num_passes = 1
            bw.write_u2s(
                1,
                &[
                    U2s::Val(1),
                    U2s::Val(2),
                    U2s::Val(3),
                    U2s::BitsOffset { n: 3, off: 4 },
                ],
            )?;
        }
        bw.write_bool(false); // have_crop
        let is_regularish = matches!(
            self.frame_type,
            FrameType::Regular | FrameType::SkipProgressive
        );
        if is_regularish {
            self.blending_info.write(bw, num_ec, true)?;
            for _ in 0..num_ec {
                self.blending_info.write(bw, num_ec, true)?;
            }
        }
        if is_regularish && let Some(anim) = metadata.animation {
            bw.write_u2s(
                self.duration,
                &[U2s::Val(0), U2s::Val(1), U2s::Bits(8), U2s::Bits(32)],
            )?;
            if anim.have_timecodes {
                bw.write_bits(0, 32);
            }
        }
        // Decoders derive `is_last = false` for non-regularish frame types
        // (e.g. ReferenceOnly) and always read `save_as_reference` there.
        let effective_is_last = is_regularish && self.is_last;
        if is_regularish {
            bw.write_bool(self.is_last);
        }
        if self.frame_type != FrameType::Lf && !effective_is_last {
            bw.write_bits(u64::from(self.save_as_reference), 2);
        }
        // Duration is serialized only for regularish frames with animation
        // metadata; decoders otherwise use zero.
        let effective_duration = if is_regularish && metadata.animation.is_some() {
            self.duration
        } else {
            0
        };
        let can_be_referenced = !effective_is_last
            && self.frame_type != FrameType::Lf
            && (effective_duration == 0 || self.save_as_reference != 0);
        let save_before_ct_default =
            can_be_referenced && self.blending_info.mode == BlendingMode::Replace && is_regularish;
        if self.frame_type == FrameType::ReferenceOnly || save_before_ct_default {
            bw.write_bool(self.save_before_ct);
        }
        bw.write_string(&self.name)?;
        self.restoration.write(bw, self.encoding)?;
        bw.write_u64_varlen(0); // extensions
        bw.check()
    }

    fn validate(&self, metadata: &ImageMetadata) -> Result<()> {
        // Pre-validate before the first write so errors never corrupt `bw`.
        if self.frame_type == FrameType::Lf {
            return Err(EncodeError::Unsupported("LF frame encoding"));
        }
        if self.flags & 0x20 != 0 {
            // USE_LF_FRAME: decoder omits upsampling fields; unsupported here.
            return Err(EncodeError::Unsupported("USE_LF_FRAME flag"));
        }
        if self.encoding == FrameEncoding::VarDct && self.group_size_shift != 1 {
            return Err(EncodeError::UnrepresentableValue("group_size_shift"));
        }
        if self.restoration.epf_iters > 3 {
            return Err(EncodeError::UnrepresentableValue("epf_iters"));
        }
        if self.encoding == FrameEncoding::Modular
            && self.restoration.epf_iters > 0
            && !self.restoration.is_all_default()
            && !(self.restoration.epf_sigma_for_modular.is_finite()
                && self.restoration.epf_sigma_for_modular > 0.0
                && f32_to_f16(self.restoration.epf_sigma_for_modular).is_ok_and(|b| b != 0))
        {
            return Err(EncodeError::UnrepresentableValue("epf_sigma_for_modular"));
        }
        if self.name.len() > 1071 {
            return Err(EncodeError::UnrepresentableValue("name length"));
        }
        {
            let num_ec = metadata.extra_channels.len();
            let needs_alpha = num_ec > 0
                && matches!(
                    self.blending_info.mode,
                    BlendingMode::Blend | BlendingMode::AlphaWeightedAdd
                );
            if needs_alpha
                && (self.blending_info.alpha_channel > 10
                    || usize::try_from(self.blending_info.alpha_channel).is_ok_and(|a| a >= num_ec))
            {
                return Err(EncodeError::UnrepresentableValue("alpha_channel"));
            }
            let writes_source = !(self.blending_info.mode == BlendingMode::Replace);
            if writes_source && self.blending_info.source > 3 {
                return Err(EncodeError::UnrepresentableValue("blending source"));
            }
        }
        if self.group_size_shift > 3 {
            return Err(EncodeError::UnrepresentableValue("group_size_shift"));
        }
        if self.x_qm_scale > 7 || self.b_qm_scale > 7 {
            return Err(EncodeError::UnrepresentableValue("qm_scale"));
        }
        if self.save_as_reference > 3 {
            return Err(EncodeError::UnrepresentableValue("save_as_reference"));
        }
        Ok(())
    }
}

/// Helper kept for future cropped-frame encoding.
#[allow(
    dead_code,
    reason = "reserved for animation crop rectangles in slice 5"
)]
pub(crate) fn write_crop_coord(value: i32, bw: &mut BitWriter) -> Result<()> {
    bw.write_u2s(
        pack_signed(value),
        &[
            U2s::Bits(8),
            U2s::BitsOffset { n: 11, off: 256 },
            U2s::BitsOffset { n: 14, off: 2304 },
            U2s::BitsOffset { n: 30, off: 18_688 },
        ],
    )
}
