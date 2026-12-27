//! Frame header syntax, restoration filter and blending information.

use crate::bit_reader::{BitReader, U2s};
use crate::error::{Error, Result};
use crate::headers::Size;
use crate::headers::{ImageMetadata, bits, bool_, u2s, unpack_signed};

/// Frame kinds from the spec (`frame_type` field, 2 bits).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FrameType {
    Regular = 0,
    Lf = 1,
    ReferenceOnly = 2,
    SkipProgressive = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Encoding {
    VarDct = 0,
    Modular = 1,
}

/// Frame flag bits.
pub(crate) mod flags {
    pub const ENABLE_NOISE: u64 = 1;
    pub const ENABLE_PATCHES: u64 = 2;
    pub const ENABLE_SPLINES: u64 = 0x10;
    pub const USE_LF_FRAME: u64 = 0x20;
    pub const SKIP_ADAPTIVE_LF_SMOOTHING: u64 = 0x80;
}

#[derive(Clone, Debug, PartialEq)]
#[allow(
    clippy::struct_field_names,
    reason = "field names mirror spec syntax elements"
)]
pub(crate) struct Passes {
    pub num_passes: u32,
    pub num_ds: u32,
    pub shift: Vec<u32>,
    pub downsample: Vec<u32>,
    pub last_pass: Vec<u32>,
}

impl Default for Passes {
    fn default() -> Self {
        Self {
            num_passes: 1,
            num_ds: 0,
            shift: Vec::new(),
            downsample: Vec::new(),
            last_pass: Vec::new(),
        }
    }
}

impl Passes {
    fn read(br: &mut BitReader<'_>) -> Result<Self> {
        let num_passes = u2s(
            br,
            &[
                U2s::Val(1),
                U2s::Val(2),
                U2s::Val(3),
                U2s::BitsOffset { n: 3, off: 4 },
            ],
        )?;
        if num_passes > 11 {
            return Err(Error::InvalidValue("frame passes"));
        }
        let mut passes = Self {
            num_passes,
            ..Self::default()
        };
        if num_passes != 1 {
            let num_ds = u2s(
                br,
                &[
                    U2s::Val(0),
                    U2s::Val(1),
                    U2s::Val(2),
                    U2s::BitsOffset { n: 1, off: 3 },
                ],
            )?;
            passes.num_ds = num_ds;
            passes
                .shift
                .try_reserve_exact((num_passes - 1) as usize)
                .map_err(|_| Error::SizeOverflow)?;
            for _ in 0..(num_passes - 1) {
                passes.shift.push(bits(br, 2)?);
            }
            passes
                .downsample
                .try_reserve_exact(num_ds as usize)
                .map_err(|_| Error::SizeOverflow)?;
            for _ in 0..num_ds {
                passes.downsample.push(u2s(
                    br,
                    &[U2s::Val(1), U2s::Val(2), U2s::Val(4), U2s::Val(8)],
                )?);
            }
            passes
                .last_pass
                .try_reserve_exact(num_ds as usize)
                .map_err(|_| Error::SizeOverflow)?;
            for _ in 0..num_ds {
                passes.last_pass.push(u2s(
                    br,
                    &[U2s::Val(0), U2s::Val(1), U2s::Val(2), U2s::Bits(3)],
                )?);
            }
        }
        Ok(passes)
    }

    /// Downsampling bracket (min, max) shift for a pass, per spec.
    #[allow(
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    pub(crate) fn downsampling_bracket(&self, pass: usize) -> (usize, usize) {
        let mut max_shift: i32 = 3;
        let mut min_shift: i32 = 3;
        for i in 0..=pass {
            max_shift = min_shift;
            let mut found = false;
            for j in 0..self.num_ds as usize {
                if i == self.last_pass[j] as usize {
                    min_shift = self.downsample[j].ilog2() as i32;
                    found = true;
                }
            }
            if i + 1 == self.num_passes as usize {
                min_shift = 0;
                found = true;
            }
            if !found {
                min_shift = max_shift;
            }
        }
        if min_shift < max_shift {
            (min_shift as usize, (max_shift - 1) as usize)
        } else {
            (1, 0)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BlendingMode {
    Replace = 0,
    Add = 1,
    Blend = 2,
    AlphaWeightedAdd = 3,
    Mul = 4,
}

impl BlendingMode {
    pub(crate) fn from_raw(v: u32) -> Option<Self> {
        Some(match v {
            0 => BlendingMode::Replace,
            1 => BlendingMode::Add,
            2 => BlendingMode::Blend,
            3 => BlendingMode::AlphaWeightedAdd,
            4 => BlendingMode::Mul,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BlendingInfo {
    pub mode: BlendingMode,
    pub alpha_channel: u32,
    pub clamp: bool,
    /// Reference slot index (0 = current canvas / previous frame).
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
    fn read(br: &mut BitReader<'_>, num_extra_channels: u32, full_frame: bool) -> Result<Self> {
        let raw = u2s(
            br,
            &[
                U2s::Val(0),
                U2s::Val(1),
                U2s::Val(2),
                U2s::BitsOffset { n: 2, off: 3 },
            ],
        )?;
        let mode = BlendingMode::from_raw(raw).ok_or(Error::InvalidEnum(raw, "blending mode"))?;
        let needs_alpha = num_extra_channels > 0
            && matches!(mode, BlendingMode::Blend | BlendingMode::AlphaWeightedAdd);
        let alpha_channel = if needs_alpha {
            u2s(
                br,
                &[
                    U2s::Val(0),
                    U2s::Val(1),
                    U2s::Val(2),
                    U2s::BitsOffset { n: 3, off: 3 },
                ],
            )?
        } else {
            0
        };
        let clamp = (needs_alpha || mode == BlendingMode::Mul) && bool_(br)?;
        let source = if full_frame && mode == BlendingMode::Replace {
            0
        } else {
            u2s(br, &[U2s::Val(0), U2s::Val(1), U2s::Val(2), U2s::Val(3)])?
        };
        Ok(Self {
            mode,
            alpha_channel,
            clamp,
            source,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RestorationFilter {
    pub gab: bool,
    pub gab_x_weight1: f32,
    pub gab_x_weight2: f32,
    pub gab_y_weight1: f32,
    pub gab_y_weight2: f32,
    pub gab_b_weight1: f32,
    pub gab_b_weight2: f32,
    pub epf_iters: u32,
    pub epf_sharp_lut: [f32; 8],
    pub epf_channel_scale: [f32; 3],
    pub epf_pass1_zeroflush: f32,
    pub epf_pass2_zeroflush: f32,
    pub epf_quant_mul: f32,
    pub epf_pass0_sigma_scale: f32,
    pub epf_pass2_sigma_scale: f32,
    pub epf_border_sad_mul: f32,
    pub epf_sigma_for_modular: f32,
}

impl Default for RestorationFilter {
    fn default() -> Self {
        Self {
            gab: true,
            gab_x_weight1: 0.115_169_525,
            gab_x_weight2: 0.061_248_592,
            gab_y_weight1: 0.115_169_525,
            gab_y_weight2: 0.061_248_592,
            gab_b_weight1: 0.115_169_525,
            gab_b_weight2: 0.061_248_592,
            epf_iters: 2,
            epf_sharp_lut: [
                0.0,
                1.0 / 7.0,
                2.0 / 7.0,
                3.0 / 7.0,
                4.0 / 7.0,
                5.0 / 7.0,
                6.0 / 7.0,
                1.0,
            ],
            epf_channel_scale: [40.0, 5.0, 3.5],
            epf_pass1_zeroflush: 0.45,
            epf_pass2_zeroflush: 0.6,
            epf_quant_mul: 0.46,
            epf_pass0_sigma_scale: 0.9,
            epf_pass2_sigma_scale: 6.5,
            epf_border_sad_mul: 2.0 / 3.0,
            epf_sigma_for_modular: 1.0,
        }
    }
}

impl RestorationFilter {
    #[allow(
        clippy::field_reassign_with_default,
        reason = "fields are filled by conditional spec reads in normative order"
    )]
    fn read(br: &mut BitReader<'_>, encoding: Encoding) -> Result<Self> {
        if bool_(br)? {
            return Ok(Self::default());
        }
        let mut rf = Self::default();
        rf.gab = bool_(br)?;
        if rf.gab && bool_(br)? {
            rf.gab_x_weight1 = br.read_f32()?;
            rf.gab_x_weight2 = br.read_f32()?;
            rf.gab_y_weight1 = br.read_f32()?;
            rf.gab_y_weight2 = br.read_f32()?;
            rf.gab_b_weight1 = br.read_f32()?;
            rf.gab_b_weight2 = br.read_f32()?;
        }
        rf.epf_iters = bits(br, 2)?;
        if rf.epf_iters > 0 {
            if encoding == Encoding::VarDct && bool_(br)? {
                for v in &mut rf.epf_sharp_lut {
                    *v = br.read_f32()?;
                }
            }
            if bool_(br)? {
                for v in &mut rf.epf_channel_scale {
                    *v = br.read_f32()?;
                }
                rf.epf_pass1_zeroflush = br.read_f32()?;
                rf.epf_pass2_zeroflush = br.read_f32()?;
            }
            if bool_(br)? {
                if encoding == Encoding::VarDct {
                    rf.epf_quant_mul = br.read_f32()?;
                }
                rf.epf_pass0_sigma_scale = br.read_f32()?;
                rf.epf_pass2_sigma_scale = br.read_f32()?;
                rf.epf_border_sad_mul = br.read_f32()?;
            }
            if encoding == Encoding::Modular {
                rf.epf_sigma_for_modular = br.read_f32()?;
            }
        }
        br.read_extensions()?;
        if (1.0 + (rf.gab_x_weight1 + rf.gab_x_weight2) * 4.0).abs() < 1e-6
            || (1.0 + (rf.gab_y_weight1 + rf.gab_y_weight2) * 4.0).abs() < 1e-6
            || (1.0 + (rf.gab_b_weight1 + rf.gab_b_weight2) * 4.0).abs() < 1e-6
            || !rf.epf_sigma_for_modular.is_finite()
            || rf.epf_sigma_for_modular <= 0.0
        {
            return Err(Error::InvalidValue("restoration filter"));
        }
        Ok(rf)
    }
}

const H_SHIFT: [u32; 4] = [0, 1, 1, 0];
const V_SHIFT: [u32; 4] = [0, 1, 0, 1];

#[derive(Clone, Debug)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "fields mirror normative spec syntax elements one-to-one"
)]
pub(crate) struct FrameHeader {
    pub frame_type: FrameType,
    pub encoding: Encoding,
    pub flags: u64,
    pub do_ycbcr: bool,
    pub jpeg_upsampling: [u32; 3],
    pub upsampling: u32,
    pub ec_upsampling: Vec<u32>,
    pub group_size_shift: u32,
    pub x_qm_scale: u32,
    pub b_qm_scale: u32,
    pub passes: Passes,
    pub lf_level: u32,
    pub x0: i32,
    pub y0: i32,
    pub width: u32,
    pub height: u32,
    pub blending_info: BlendingInfo,
    pub ec_blending_info: Vec<BlendingInfo>,
    pub duration: u32,
    pub is_last: bool,
    pub save_as_reference: u32,
    pub save_before_ct: bool,
    pub name: String,
    pub restoration: RestorationFilter,
}

impl FrameHeader {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "operands are bounded by earlier validation (bit-reader widths, sample/table limits); casts cannot truncate or wrap on reachable paths"
    )]
    #[allow(
        clippy::too_many_lines,
        reason = "single-pass spec decode procedure; splitting would obscure the normative step order"
    )]
    pub(crate) fn read(
        br: &mut BitReader<'_>,
        metadata: &ImageMetadata,
        image_size: Size,
    ) -> Result<Self> {
        br.jump_to_byte_boundary();
        let num_ec = metadata.extra_channels.len() as u32;
        // Upstream postprocess shifts every serialized extra-channel upsampling
        // factor by dim_shift; store the effective factor directly so modular
        // channel sizing and render upsampling agree.
        let mut default_ec_upsampling: Vec<u32> = Vec::new();
        default_ec_upsampling
            .try_reserve_exact(num_ec as usize)
            .map_err(|_| Error::SizeOverflow)?;
        for ec in &metadata.extra_channels {
            default_ec_upsampling.push(1u32 << ec.dim_shift);
        }
        if bool_(br)? {
            return Ok(Self {
                frame_type: FrameType::Regular,
                encoding: Encoding::VarDct,
                flags: 0,
                do_ycbcr: false,
                jpeg_upsampling: [0, 0, 0],
                upsampling: 1,
                ec_upsampling: default_ec_upsampling,
                group_size_shift: 1,
                x_qm_scale: 3,
                b_qm_scale: 2,
                passes: Passes::default(),
                lf_level: 0,
                x0: 0,
                y0: 0,
                width: image_size.width,
                height: image_size.height,
                blending_info: BlendingInfo::default(),
                ec_blending_info: vec![BlendingInfo::default(); num_ec as usize],
                duration: 0,
                is_last: true,
                save_as_reference: 0,
                save_before_ct: false,
                name: String::new(),
                restoration: RestorationFilter::default(),
            });
        }
        let frame_type = match bits(br, 2)? {
            0 => FrameType::Regular,
            1 => FrameType::Lf,
            2 => FrameType::ReferenceOnly,
            _ => FrameType::SkipProgressive,
        };
        let encoding = if bits(br, 1)? == 0 {
            Encoding::VarDct
        } else {
            Encoding::Modular
        };
        let flags = br.read_u64_varlen()?;
        let do_ycbcr = if metadata.xyb_encoded {
            false
        } else {
            bool_(br)?
        };
        let mut jpeg_upsampling = [0u32; 3];
        if do_ycbcr && flags & flags::USE_LF_FRAME == 0 {
            for slot in &mut jpeg_upsampling {
                *slot = bits(br, 2)?;
            }
        }
        let upsampling = if flags & flags::USE_LF_FRAME == 0 {
            u2s(br, &[U2s::Val(1), U2s::Val(2), U2s::Val(4), U2s::Val(8)])?
        } else {
            1
        };
        let mut ec_upsampling: Vec<u32> = Vec::new();
        if flags & flags::USE_LF_FRAME == 0 {
            ec_upsampling
                .try_reserve_exact(num_ec as usize)
                .map_err(|_| Error::SizeOverflow)?;
            for ec in &metadata.extra_channels {
                let v = u2s(br, &[U2s::Val(1), U2s::Val(2), U2s::Val(4), U2s::Val(8)])?;
                let effective = v << ec.dim_shift;
                if effective < upsampling || effective > 8 {
                    return Err(Error::InvalidValue("extra channel upsampling"));
                }
                ec_upsampling.push(effective);
            }
        } else {
            ec_upsampling = default_ec_upsampling;
        }
        let group_size_shift = if encoding == Encoding::Modular {
            bits(br, 2)?
        } else {
            1
        };
        let x_qm_scale = if encoding == Encoding::VarDct && metadata.xyb_encoded {
            bits(br, 3)?
        } else {
            3
        };
        let b_qm_scale = if encoding == Encoding::VarDct && metadata.xyb_encoded {
            bits(br, 3)?
        } else {
            2
        };
        let passes = if frame_type == FrameType::ReferenceOnly {
            Passes::default()
        } else {
            Passes::read(br)?
        };
        let lf_level = if frame_type == FrameType::Lf {
            u2s(br, &[U2s::Val(1), U2s::Val(2), U2s::Val(3), U2s::Val(4)])?
        } else {
            0
        };
        let have_crop = if frame_type == FrameType::Lf {
            false
        } else {
            bool_(br)?
        };
        let crop_coder = [
            U2s::Bits(8),
            U2s::BitsOffset { n: 11, off: 256 },
            U2s::BitsOffset { n: 14, off: 2304 },
            U2s::BitsOffset { n: 30, off: 18_688 },
        ];
        let (x0, y0) = if have_crop && frame_type != FrameType::ReferenceOnly {
            (
                unpack_signed(u2s(br, &crop_coder)?),
                unpack_signed(u2s(br, &crop_coder)?),
            )
        } else {
            (0, 0)
        };
        let (frame_width, frame_height) = if have_crop {
            (u2s(br, &crop_coder)?, u2s(br, &crop_coder)?)
        } else {
            (0, 0)
        };
        let width = if frame_width == 0 {
            image_size.width
        } else {
            frame_width
        };
        let height = if frame_height == 0 {
            image_size.height
        } else {
            frame_height
        };
        let completely_covers = !have_crop
            || (x0 <= 0
                && y0 <= 0
                && i64::from(frame_width) + i64::from(x0) >= i64::from(image_size.width)
                && i64::from(frame_height) + i64::from(y0) >= i64::from(image_size.height));
        let full_frame = !have_crop || completely_covers;
        let is_regularish = matches!(frame_type, FrameType::Regular | FrameType::SkipProgressive);
        let (blending_info, ec_blending_info) = if is_regularish {
            let bi = BlendingInfo::read(br, num_ec, full_frame)?;
            let mut ec = Vec::new();
            ec.try_reserve_exact(num_ec as usize)
                .map_err(|_| Error::SizeOverflow)?;
            for _ in 0..num_ec {
                ec.push(BlendingInfo::read(br, num_ec, full_frame)?);
            }
            (bi, ec)
        } else {
            (BlendingInfo::default(), Vec::new())
        };
        let have_animation = metadata.animation.is_some();
        let have_timecode = metadata.animation.is_some_and(|anim| anim.have_timecodes);
        let duration = if is_regularish && have_animation {
            u2s(br, &[U2s::Val(0), U2s::Val(1), U2s::Bits(8), U2s::Bits(32)])?
        } else {
            0
        };
        if is_regularish && have_timecode {
            let _timecode = bits(br, 32)?;
        }
        let is_last = if is_regularish {
            bool_(br)?
        } else {
            frame_type == FrameType::Regular
        };
        let save_as_reference = if frame_type != FrameType::Lf && !is_last {
            bits(br, 2)?
        } else {
            0
        };
        let can_be_referenced =
            !is_last && frame_type != FrameType::Lf && (duration == 0 || save_as_reference != 0);
        let save_before_ct_default = can_be_referenced
            && blending_info.mode == BlendingMode::Replace
            && full_frame
            && is_regularish;
        // The save_before_ct field is serialized for ReferenceOnly frames
        // and for regular frames whose computed default is true.
        let save_before_ct = if frame_type == FrameType::ReferenceOnly || save_before_ct_default {
            bool_(br)?
        } else {
            frame_type == FrameType::Lf
        };
        let name = br.read_string()?;
        let restoration = RestorationFilter::read(br, encoding)?;
        br.read_extensions()?;
        let header = Self {
            frame_type,
            encoding,
            flags,
            do_ycbcr,
            jpeg_upsampling,
            upsampling,
            ec_upsampling,
            group_size_shift,
            x_qm_scale,
            b_qm_scale,
            passes,
            lf_level,
            x0,
            y0,
            width,
            height,
            blending_info,
            ec_blending_info,
            duration,
            is_last,
            save_as_reference,
            save_before_ct,
            name,
            restoration,
        };
        // Group grids are multiplied before the TOC entry cap runs; reject
        // overflowing products here rather than wrapping or panicking on
        // 32-bit targets.
        let (gx, gy) = header.size_groups();
        if gx.checked_mul(gy).is_none() {
            return Err(Error::SizeOverflow);
        }
        let (lx, ly) = header.size_lf_groups();
        if lx.checked_mul(ly).is_none() {
            return Err(Error::SizeOverflow);
        }
        Ok(header)
    }

    /// Whether this frame is stored into a reference slot after decoding
    /// (upstream `stored_slot` condition).
    pub(crate) fn can_be_referenced(&self) -> bool {
        !self.is_last
            && self.frame_type != FrameType::Lf
            && (self.duration == 0 || self.save_as_reference != 0)
    }

    pub(crate) fn has_patches(&self) -> bool {
        self.flags & flags::ENABLE_PATCHES != 0
    }

    pub(crate) fn has_noise(&self) -> bool {
        self.flags & flags::ENABLE_NOISE != 0
    }

    pub(crate) fn has_splines(&self) -> bool {
        self.flags & flags::ENABLE_SPLINES != 0
    }

    pub(crate) fn has_lf_frame(&self) -> bool {
        self.flags & flags::USE_LF_FRAME != 0
    }

    pub(crate) fn should_do_adaptive_lf_smoothing(&self) -> bool {
        self.flags & flags::SKIP_ADAPTIVE_LF_SMOOTHING == 0
            && !self.has_lf_frame()
            && self.encoding == Encoding::VarDct
    }

    pub(crate) fn is_visible(&self) -> bool {
        (self.is_last || self.duration > 0)
            && matches!(
                self.frame_type,
                FrameType::Regular | FrameType::SkipProgressive
            )
    }

    /// log2 of the group dimension in pixels.
    pub(crate) fn log_group_dim(&self) -> usize {
        // GROUP_DIM = 256 (2^8); log_group_dim = 8 - 1 + group_size_shift.
        7 + self.group_size_shift as usize
    }

    pub(crate) fn group_dim(&self) -> usize {
        1usize << self.log_group_dim()
    }

    pub(crate) fn lf_group_dim(&self) -> usize {
        self.group_dim() * 8
    }

    /// Number of groups covering the coded frame.
    pub(crate) fn num_groups(&self) -> usize {
        let (gx, gy) = self.size_groups();
        gx.saturating_mul(gy)
    }

    pub(crate) fn size_groups(&self) -> (usize, usize) {
        let gd = self.group_dim();
        let (w, h) = self.size();
        (w.div_ceil(gd), h.div_ceil(gd))
    }

    pub(crate) fn num_lf_groups(&self) -> usize {
        let (gx, gy) = self.size_lf_groups();
        gx.saturating_mul(gy)
    }

    pub(crate) fn size_lf_groups(&self) -> (usize, usize) {
        let gd = self.group_dim();
        let (w, h) = self.size_blocks();
        (w.div_ceil(gd), h.div_ceil(gd))
    }

    /// Coded size before frame upsampling is applied.
    pub(crate) fn size(&self) -> (usize, usize) {
        let (w, h) = self.size_upsampled();
        let up = self.upsampling as usize;
        (w.div_ceil(up), h.div_ceil(up))
    }

    /// Coded size in 8x8 blocks, honouring JPEG chroma subsampling shifts.
    pub(crate) fn size_blocks(&self) -> (usize, usize) {
        let (w, h) = self.size();
        (
            (w.div_ceil(8 << self.maxhs())) << self.maxhs(),
            (h.div_ceil(8 << self.maxvs())) << self.maxvs(),
        )
    }

    /// Coded size including padding pixels (modular frames are unpadded).
    pub(crate) fn size_padded(&self) -> (usize, usize) {
        if self.encoding == Encoding::Modular {
            self.size()
        } else {
            let (bw, bh) = self.size_blocks();
            (bw * 8, bh * 8)
        }
    }

    /// Frame size after upsampling (and LF-frame downscaling by `lf_level`).
    pub(crate) fn size_upsampled(&self) -> (usize, usize) {
        let divisor = 1usize << (3 * self.lf_level as usize);
        (
            (self.width as usize).div_ceil(divisor),
            (self.height as usize).div_ceil(divisor),
        )
    }

    pub(crate) fn num_toc_entries(&self) -> usize {
        let num_groups = self.num_groups();
        let num_dc_groups = self.num_lf_groups();
        if num_groups == 1 && self.passes.num_passes == 1 {
            1
        } else {
            2usize
                .saturating_add(num_dc_groups)
                .saturating_add(num_groups.saturating_mul(self.passes.num_passes as usize))
        }
    }

    pub(crate) fn duration_ms(&self, tps_numerator: u32, tps_denominator: u32) -> f64 {
        if tps_numerator == 0 {
            return 0.0;
        }
        f64::from(self.duration) * 1000.0 * f64::from(tps_denominator) / f64::from(tps_numerator)
    }

    pub(crate) fn hshift(&self, c: usize) -> usize {
        let maxhs = self.maxhs();
        (maxhs as usize) - (H_SHIFT[self.jpeg_upsampling[c] as usize] as usize)
    }

    pub(crate) fn vshift(&self, c: usize) -> usize {
        (self.maxvs() as usize) - (V_SHIFT[self.jpeg_upsampling[c] as usize] as usize)
    }

    fn maxhs(&self) -> u32 {
        self.jpeg_upsampling
            .iter()
            .map(|&ch| H_SHIFT[ch as usize])
            .max()
            .unwrap_or(0)
    }

    fn maxvs(&self) -> u32 {
        self.jpeg_upsampling
            .iter()
            .map(|&ch| V_SHIFT[ch as usize])
            .max()
            .unwrap_or(0)
    }
}
