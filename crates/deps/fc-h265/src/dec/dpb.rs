//! Decoded picture representation and Decoded Picture Buffer (DPB, §8.3.2,
//! Annex C.5.2) with explicit peak-memory budgeting (R-MEM-01, R-MEM-03).
//!
//! Each [`Picture`] stores full coded samples as `u16` planar buffers (native
//! 8-bit or 10-bit precision) together with conformance-window crop offsets,
//! POC/PTS metadata, and the per-4×4/per-8×8 syntax grids needed by inter
//! prediction (TMVP/merge/AMVP) and loop filtering (deblocking/SAO).

use std::collections::VecDeque;
use std::sync::{Arc, Weak};

use crate::dec::{DecodeError, DecodeResult};
use crate::ps::Sps;

/// Default peak working-set cap (1 GiB) when callers do not configure a
/// tighter budget. Prevents hostile SPS headers from allocating tens of GiB.
pub const DEFAULT_MEMORY_BUDGET_BYTES: usize = 1024 * 1024 * 1024;

/// Maximum coded DPB size allowed by ITU-T H.265 (§A.4.1 `MaxDpbPicBuf` + slack).
pub const MAX_DPB_PICTURES: usize = 16;

/// One planar sample buffer with row stride measured in `u16` samples.
#[derive(Debug, Clone)]
pub struct Plane {
    /// Sample storage, row-major, `stride * height` elements.
    pub data: Vec<u16>,
    /// Row stride in `u16` samples (at least `width`).
    pub stride: usize,
    /// Coded plane width in samples.
    pub width: usize,
    /// Coded plane height in samples.
    pub height: usize,
}

impl Plane {
    /// Allocates a zero-initialized plane using fallible reservation.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::Overflow`] on size overflow or
    /// [`DecodeError::Allocation`] if reservation fails.
    pub fn try_new(width: usize, height: usize) -> DecodeResult<Self> {
        let len = width
            .checked_mul(height)
            .ok_or(DecodeError::Overflow("plane sample count overflow"))?;
        let mut data = Vec::new();
        data.try_reserve_exact(len)
            .map_err(|_| DecodeError::Allocation("picture plane buffer"))?;
        data.resize(len, 0);
        Ok(Self {
            data,
            stride: width,
            width,
            height,
        })
    }

    /// Reads sample `(x, y)` clamped to `[0, width - 1] × [0, height - 1]`.
    #[must_use]
    pub fn sample_clamped(&self, x: isize, y: isize) -> u16 {
        if self.width == 0 || self.height == 0 {
            return 0;
        }
        let max_x = isize::try_from(self.width - 1).unwrap_or(0);
        let max_y = isize::try_from(self.height - 1).unwrap_or(0);
        let cx = usize::try_from(x.clamp(0, max_x)).unwrap_or(0);
        let cy = usize::try_from(y.clamp(0, max_y)).unwrap_or(0);
        self.data.get(cy * self.stride + cx).copied().unwrap_or(0)
    }

    /// Exact heap footprint of this plane in bytes.
    #[must_use]
    pub fn byte_size(width: usize, height: usize) -> Option<usize> {
        width.checked_mul(height)?.checked_mul(size_of::<u16>())
    }
}

/// Prediction mode recorded per 4×4 block.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum BlockPredMode {
    /// Intra-predicted (or PCM) block.
    #[default]
    Intra,
    /// Inter-predicted (including skip/merge) block.
    Inter,
}

/// One motion vector in quarter-luma-sample units (x, y).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Mv {
    pub x: i32,
    pub y: i32,
}

/// Per-4×4 motion information stored for spatial/temporal MV derivation and
/// deblocking boundary-strength decisions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MvField {
    /// Reference picture POC per list (`[L0, L1]`).
    pub ref_poc: [i32; 2],
    /// Reference list index per list (`[L0, L1]`), `-1` if unused.
    pub ref_idx: [i8; 2],
    /// Motion vector in quarter-pel units per list (`[L0, L1]`).
    pub mv: [Mv; 2],
    /// Whether each prediction list is active (`[L0, L1]`).
    pub pred_flag: [bool; 2],
    /// Whether the reference picture in each list is long-term (`[L0, L1]`).
    pub is_long_term: [bool; 2],
}

/// Flag bits stored in [`DeblockInfo::flags`].
pub const DBF_VERT_TU_EDGE: u8 = 1 << 0;
pub const DBF_HORIZ_TU_EDGE: u8 = 1 << 1;
pub const DBF_VERT_PU_EDGE: u8 = 1 << 2;
pub const DBF_HORIZ_PU_EDGE: u8 = 1 << 3;
pub const DBF_NON_ZERO_LUMA: u8 = 1 << 4;
pub const DBF_NO_LOOP_FILTER: u8 = 1 << 5;
pub const DBF_DECODED: u8 = 1 << 6;
pub const DBF_MODE_VALID: u8 = 1 << 7;

/// Deblocking edge flags recorded on the 4×4 grid (matches vertical/horizontal
/// transform/PU boundaries on the 8×8 deblocking grid).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeblockInfo {
    /// Bitmask of `DBF_*` edge and filter-control flags.
    pub flags: u8,
    /// `QpY` active for this block (used by deblocking `beta`/`tc`).
    pub qp_y: i8,
    /// Slice-segment address owning this block (for cross-slice boundary checks).
    pub slice_addr: u32,
    /// Tile index owning this block (for cross-tile boundary checks).
    pub tile_id: u32,
}

impl DeblockInfo {
    /// Returns whether all bits in `mask` are set.
    #[must_use]
    pub const fn has(self, mask: u8) -> bool {
        (self.flags & mask) == mask
    }

    /// Sets the bits in `mask`.
    pub const fn set(&mut self, mask: u8) {
        self.flags |= mask;
    }
}

/// Per-CTB SAO parameters (§7.3.8.3, §8.7.3).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SaoComponent {
    /// 0 = none, 1 = band offset (BO), 2 = edge offset (EO).
    pub type_idx: u8,
    /// Signed offsets `offsets[0..4]` (pre-scaled by `1 << sao_shift`).
    pub offsets: [i16; 4],
    /// Band position `0..=31` (for BO) or edge class `0..=3` (for EO).
    pub class_or_band: u8,
}

/// Per-CTB SAO record covering Y, Cb, Cr.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SaoParams {
    pub comp: [SaoComponent; 3],
}

/// Reference classification in the DPB (§8.3.2).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RefStatus {
    /// Not used for reference (eligible for eviction once output).
    #[default]
    Unused,
    /// Marked "used for short-term reference".
    ShortTerm,
    /// Marked "used for long-term reference".
    LongTerm,
}

/// Picture classification affecting IRAP / RASL handling.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PictureKind {
    /// Regular coded picture.
    #[default]
    Normal,
    /// Instantaneous Decoding Refresh (IRAP IDR) picture.
    Idr,
    /// Random Access Skipped Leading (RASL) picture.
    Rasl,
}

/// One decoded HEVC picture with coded planes, conformance crop, and side data.
#[derive(Debug, Clone)]
pub struct Picture {
    /// Coded picture width in luma samples (multiple of `MinCbSizeY`).
    pub width: usize,
    /// Coded picture height in luma samples (multiple of `MinCbSizeY`).
    pub height: usize,
    /// Conformance window crop `(left, top, right, bottom)` in luma samples.
    pub crop: (usize, usize, usize, usize),
    /// `chroma_format_idc` (1 = 4:2:0).
    pub chroma_format_idc: u8,
    /// Luma bit depth (8 or 10).
    pub bit_depth_luma: u8,
    /// Chroma bit depth (8 or 10).
    pub bit_depth_chroma: u8,
    /// `[Y, Cb, Cr]` sample planes.
    pub planes: [Plane; 3],
    /// Picture order count (`PicOrderCntVal`).
    pub poc: i32,
    /// Presentation timestamp carried from the input access unit, if any.
    pub pts: Option<i64>,
    /// Whether this picture is marked for output (`pic_output_flag`).
    pub output_flag: bool,
    /// Width of the 4×4-unit metadata grid (`width / 4`).
    pub grid_w4: usize,
    /// Height of the 4×4-unit metadata grid (`height / 4`).
    pub grid_h4: usize,
    /// Width of the CTB grid (`width.div_ceil(ctb_size)`).
    pub ctb_w: usize,
    /// Height of the CTB grid (`height.div_ceil(ctb_size)`).
    pub ctb_h: usize,
    /// Per-4×4 prediction mode (intra vs inter).
    pub pred_mode: Vec<BlockPredMode>,
    /// Per-4×4 luma intra prediction mode (`0..=34`).
    pub intra_mode_y: Vec<u8>,
    /// Per-4×4 motion field.
    pub mv_field: Vec<MvField>,
    /// Per-4×4 deblocking metadata.
    pub deblock: Vec<DeblockInfo>,
    /// Per-CTB SAO parameters.
    pub sao: Vec<SaoParams>,
    /// Effective `QpY` slice-level initialization for fallback queries.
    pub slice_qp_y: i32,
    /// Mutually exclusive picture kind (normal / IDR / RASL).
    pub kind: PictureKind,
    /// Temporal sub-layer id (`nuh_temporal_id_plus1 - 1`).
    pub temporal_id: u8,
}

impl Picture {
    /// Computes the exact heap byte footprint for a coded picture matching
    /// `sps` (planes + per-4×4/CTB side arrays) without allocating.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::Overflow`] if any dimension computation overflows.
    pub fn estimate_bytes(
        width: usize,
        height: usize,
        chroma_format_idc: u8,
        ctb_size: usize,
    ) -> DecodeResult<usize> {
        let (sub_w, sub_h) = chroma_subsampling(chroma_format_idc)?;
        let cw = width.div_ceil(sub_w);
        let ch = height.div_ceil(sub_h);
        let y_bytes =
            Plane::byte_size(width, height).ok_or(DecodeError::Overflow("luma plane bytes"))?;
        let c_bytes =
            Plane::byte_size(cw, ch).ok_or(DecodeError::Overflow("chroma plane bytes"))?;
        let cols_4x4 = width.div_ceil(4);
        let rows_4x4 = height.div_ceil(4);
        let cells_4x4 = cols_4x4
            .checked_mul(rows_4x4)
            .ok_or(DecodeError::Overflow("4x4 grid size overflow"))?;
        let side_per_4x4 = size_of::<BlockPredMode>()
            + size_of::<u8>()
            + size_of::<MvField>()
            + size_of::<DeblockInfo>();
        let side_bytes = cells_4x4
            .checked_mul(side_per_4x4)
            .ok_or(DecodeError::Overflow("4x4 metadata bytes overflow"))?;
        let ctb_cells = width
            .div_ceil(ctb_size.max(16))
            .checked_mul(height.div_ceil(ctb_size.max(16)))
            .ok_or(DecodeError::Overflow("CTB grid size overflow"))?;
        let sao_bytes = ctb_cells
            .checked_mul(size_of::<SaoParams>())
            .ok_or(DecodeError::Overflow("SAO metadata bytes overflow"))?;
        y_bytes
            .checked_add(c_bytes)
            .and_then(|t| t.checked_add(c_bytes))
            .and_then(|t| t.checked_add(side_bytes))
            .and_then(|t| t.checked_add(sao_bytes))
            .ok_or(DecodeError::Overflow("picture total bytes overflow"))
    }

    /// Allocates a new picture for `sps` using checked arithmetic and fallible
    /// reservations.
    ///
    /// This constructor does **not** check a memory budget on its own. Callers
    /// sharing a budget (including [`TileGrid`](crate::dec::TileGrid) maps)
    /// must preflight [`Self::estimate_bytes`] against
    /// [`Dpb::check_budget_for_new_picture`] before calling this, or use
    /// [`Dpb::allocate_picture_from_sps`].
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::Unsupported`] for non-4:2:0/non-8/10-bit formats,
    /// [`DecodeError::Overflow`] on checked-size overflow, or
    /// [`DecodeError::Allocation`] if reservation fails.
    pub fn try_new_from_sps(sps: &Sps, poc: i32, pts: Option<i64>) -> DecodeResult<Self> {
        let width = usize::try_from(sps.width).map_err(|_| DecodeError::Overflow("sps width"))?;
        let height =
            usize::try_from(sps.height).map_err(|_| DecodeError::Overflow("sps height"))?;
        if width == 0 || height == 0 {
            return Err(DecodeError::Invalid("zero coded picture dimension"));
        }
        let sub_w = usize::from(sps.sub_width_c);
        let sub_h = usize::from(sps.sub_height_c);
        let crop_l = usize::try_from(sps.conf_win[0])
            .ok()
            .and_then(|v| v.checked_mul(sub_w))
            .ok_or(DecodeError::Overflow("crop left overflow"))?;
        let crop_r = usize::try_from(sps.conf_win[1])
            .ok()
            .and_then(|v| v.checked_mul(sub_w))
            .ok_or(DecodeError::Overflow("crop right overflow"))?;
        let crop_t = usize::try_from(sps.conf_win[2])
            .ok()
            .and_then(|v| v.checked_mul(sub_h))
            .ok_or(DecodeError::Overflow("crop top overflow"))?;
        let crop_b = usize::try_from(sps.conf_win[3])
            .ok()
            .and_then(|v| v.checked_mul(sub_h))
            .ok_or(DecodeError::Overflow("crop bottom overflow"))?;
        if crop_l.saturating_add(crop_r) >= width || crop_t.saturating_add(crop_b) >= height {
            return Err(DecodeError::Invalid("conformance window covers picture"));
        }
        let ctb_size =
            usize::try_from(sps.ctb_size).map_err(|_| DecodeError::Overflow("ctb_size"))?;
        Self::try_new(
            width,
            height,
            (crop_l, crop_t, crop_r, crop_b),
            sps.chroma_format_idc,
            sps.bit_depth_luma,
            sps.bit_depth_chroma,
            ctb_size,
            poc,
            pts,
        )
    }

    /// Allocates a new picture from explicit geometry using fallible reserves.
    ///
    /// This constructor does **not** enforce a memory budget on its own; see
    /// [`Self::try_new_from_sps`] and [`Dpb::allocate_picture_from_sps`].
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::Unsupported`] for unsupported chroma/bit depth,
    /// [`DecodeError::Overflow`] on overflow, or [`DecodeError::Allocation`] on
    /// OOM.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        width: usize,
        height: usize,
        crop: (usize, usize, usize, usize),
        chroma_format_idc: u8,
        bit_depth_luma: u8,
        bit_depth_chroma: u8,
        ctb_size: usize,
        poc: i32,
        pts: Option<i64>,
    ) -> DecodeResult<Self> {
        let (sub_w, sub_h) = chroma_subsampling(chroma_format_idc)?;
        if !matches!(bit_depth_luma, 8 | 10) || !matches!(bit_depth_chroma, 8 | 10) {
            return Err(DecodeError::Unsupported("only 8-bit and 10-bit HEVC"));
        }
        if width == 0 || height == 0 {
            return Err(DecodeError::Invalid("zero coded picture dimension"));
        }
        let crop_w = crop
            .0
            .checked_add(crop.2)
            .ok_or(DecodeError::Overflow("crop horizontal overflow"))?;
        let crop_h = crop
            .1
            .checked_add(crop.3)
            .ok_or(DecodeError::Overflow("crop vertical overflow"))?;
        if crop_w >= width || crop_h >= height {
            return Err(DecodeError::Invalid("conformance window covers picture"));
        }
        let cw = width.div_ceil(sub_w);
        let ch = height.div_ceil(sub_h);
        let y_plane = Plane::try_new(width, height)?;
        let u_plane = Plane::try_new(cw, ch)?;
        let v_plane = Plane::try_new(cw, ch)?;

        let cols_4x4 = width.div_ceil(4);
        let rows_4x4 = height.div_ceil(4);
        let cells_4x4 = cols_4x4
            .checked_mul(rows_4x4)
            .ok_or(DecodeError::Overflow("4x4 grid size overflow"))?;
        let ctb_w = width.div_ceil(ctb_size.max(16));
        let ctb_h = height.div_ceil(ctb_size.max(16));
        let ctb_cells = ctb_w
            .checked_mul(ctb_h)
            .ok_or(DecodeError::Overflow("CTB grid size overflow"))?;

        let pred_mode = try_vec(cells_4x4, BlockPredMode::Intra, "pred_mode grid")?;
        let intra_mode_y = try_vec(cells_4x4, 1_u8, "intra_mode grid")?;
        let mv_field = try_vec(cells_4x4, MvField::default(), "mv_field grid")?;
        let deblock = try_vec(cells_4x4, DeblockInfo::default(), "deblock grid")?;
        let sao = try_vec(ctb_cells, SaoParams::default(), "sao grid")?;

        Ok(Self {
            width,
            height,
            crop,
            chroma_format_idc,
            bit_depth_luma,
            bit_depth_chroma,
            planes: [y_plane, u_plane, v_plane],
            poc,
            pts,
            output_flag: true,
            grid_w4: cols_4x4,
            grid_h4: rows_4x4,
            ctb_w,
            ctb_h,
            pred_mode,
            intra_mode_y,
            mv_field,
            deblock,
            sao,
            slice_qp_y: 26,
            kind: PictureKind::Normal,
            temporal_id: 0,
        })
    }

    /// Cropped output dimensions `(width, height)` in luma samples.
    #[must_use]
    pub const fn output_size(&self) -> (usize, usize) {
        (
            self.width
                .saturating_sub(self.crop.0.saturating_add(self.crop.2)),
            self.height
                .saturating_sub(self.crop.1.saturating_add(self.crop.3)),
        )
    }

    /// Index into the 4×4-unit side-data grids for luma sample `(x, y)`.
    #[must_use]
    pub const fn grid4_idx(&self, x: usize, y: usize) -> Option<usize> {
        let bx = x / 4;
        let by = y / 4;
        if bx >= self.grid_w4 || by >= self.grid_h4 {
            return None;
        }
        Some(by * self.grid_w4 + bx)
    }

    /// Exact heap footprint of this picture's allocated buffers.
    #[must_use]
    pub fn byte_footprint(&self) -> usize {
        self.planes
            .iter()
            .map(|p| p.data.capacity().saturating_mul(size_of::<u16>()))
            .sum::<usize>()
            .saturating_add(
                self.pred_mode
                    .capacity()
                    .saturating_mul(size_of::<BlockPredMode>()),
            )
            .saturating_add(self.intra_mode_y.capacity())
            .saturating_add(
                self.mv_field
                    .capacity()
                    .saturating_mul(size_of::<MvField>()),
            )
            .saturating_add(
                self.deblock
                    .capacity()
                    .saturating_mul(size_of::<DeblockInfo>()),
            )
            .saturating_add(self.sao.capacity().saturating_mul(size_of::<SaoParams>()))
    }
}

/// One output frame ready for consumption.
///
/// The cropped region starts at `(picture.crop.0, picture.crop.1)` and spans
/// `width × height` luma samples.
#[derive(Debug, Clone)]
pub struct Frame {
    /// Backing coded picture kept private so callers cannot detach it from
    /// `Dpb::tracked` via `Arc::make_mut`.
    picture: Arc<Picture>,
    /// Picture order count.
    pub poc: i32,
    /// Presentation timestamp inherited from the input access unit.
    pub pts: Option<i64>,
    /// Cropped display width in luma samples.
    pub width: usize,
    /// Cropped display height in luma samples.
    pub height: usize,
}

impl Frame {
    /// Builds an output frame handle referencing `picture`.
    #[must_use]
    pub fn from_picture(picture: Arc<Picture>) -> Self {
        let (width, height) = picture.output_size();
        Self {
            poc: picture.poc,
            pts: picture.pts,
            width,
            height,
            picture,
        }
    }

    /// Borrowed view of the backing coded picture.
    #[must_use]
    pub fn picture(&self) -> &Picture {
        &self.picture
    }
}

/// One DPB slot pairing an immutable shared picture with its mutable DPB
/// lifecycle flags so bumping/outputting a frame never blocks reference
/// marking via `Arc::get_mut`.
#[derive(Debug, Clone)]
pub struct DpbSlot {
    /// Immutable decoded picture (shared with emitted `Frame` handles).
    pub pic: Arc<Picture>,
    /// Reference status inside the DPB.
    pub ref_status: RefStatus,
    /// Whether this picture has already been moved to the output queue.
    pub outputted: bool,
}

/// Decoded Picture Buffer managing reference retention, bumping/reordering
/// (Annex C.5.2.2), and memory-budget admission.
#[derive(Debug)]
pub struct Dpb {
    /// Active picture slots currently held by the DPB.
    slots: Vec<DpbSlot>,
    /// FIFO queue of frames ready to be returned by `pop_frame`.
    output_queue: VecDeque<Frame>,
    /// Weak handles to every picture inserted into this DPB so caller-retained
    /// `Frame`s remain charged against `memory_budget_bytes` until dropped.
    tracked: Vec<Weak<Picture>>,
    /// Peak byte budget spanning every simultaneously retained picture.
    memory_budget_bytes: usize,
}

impl Default for Dpb {
    fn default() -> Self {
        Self::new()
    }
}

impl Dpb {
    /// Creates an empty DPB with [`DEFAULT_MEMORY_BUDGET_BYTES`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slots: Vec::new(),
            output_queue: VecDeque::new(),
            tracked: Vec::new(),
            memory_budget_bytes: DEFAULT_MEMORY_BUDGET_BYTES,
        }
    }

    /// Updates the peak byte budget checked before allocating new pictures.
    pub const fn set_memory_budget_bytes(&mut self, bytes: usize) {
        self.memory_budget_bytes = bytes;
    }

    /// Configured peak byte budget.
    #[must_use]
    pub const fn memory_budget_bytes(&self) -> usize {
        self.memory_budget_bytes
    }

    /// Total bytes retained by all still-live pictures managed by this DPB
    /// (reference slots, unpopped `output_queue` frames, and caller-retained
    /// `Frame` handles).
    #[must_use]
    pub fn retained_bytes(&self) -> usize {
        self.tracked
            .iter()
            .filter_map(Weak::upgrade)
            .map(|pic| pic.byte_footprint())
            .fold(0, usize::saturating_add)
    }

    /// Preflights `sps` against [`Self::memory_budget_bytes`], allocates the
    /// picture fallibly, and re-checks the actual allocated capacity before
    /// returning it (R-MEM-01).
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::MemoryLimitExceeded`] when the budget cannot
    /// accommodate the new picture (including zero budget), or any geometry /
    /// allocation error from [`Picture::try_new_from_sps`].
    pub fn allocate_picture_from_sps(
        &self,
        sps: &Sps,
        poc: i32,
        pts: Option<i64>,
    ) -> DecodeResult<Picture> {
        let width = usize::try_from(sps.width).map_err(|_| DecodeError::Overflow("sps width"))?;
        let height =
            usize::try_from(sps.height).map_err(|_| DecodeError::Overflow("sps height"))?;
        let ctb_size =
            usize::try_from(sps.ctb_size).map_err(|_| DecodeError::Overflow("ctb_size"))?;
        let est = Picture::estimate_bytes(width, height, sps.chroma_format_idc, ctb_size)?;
        self.check_budget_for_new_picture(est)?;
        let pic = Picture::try_new_from_sps(sps, poc, pts)?;
        self.check_budget_for_new_picture(pic.byte_footprint())?;
        Ok(pic)
    }

    /// All currently held DPB slots.
    #[must_use]
    pub fn slots(&self) -> &[DpbSlot] {
        &self.slots
    }

    /// Number of pictures waiting for output.
    #[must_use]
    pub fn pending_output_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| s.pic.output_flag && !s.outputted)
            .count()
    }

    /// Validates that adding a picture of `new_pic_bytes` stays within the
    /// configured memory budget, accounting for the worst-case coexisting DPB
    /// footprint (R-MEM-01, R-MEM-03).
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::MemoryLimitExceeded`] when the budget would be
    /// exceeded (including when the budget is zero).
    pub fn check_budget_for_new_picture(&self, new_pic_bytes: usize) -> DecodeResult<()> {
        if self.memory_budget_bytes == 0 {
            return Err(DecodeError::MemoryLimitExceeded);
        }
        let current = self.retained_bytes();
        let projected = current
            .checked_add(new_pic_bytes)
            .ok_or(DecodeError::MemoryLimitExceeded)?;
        if projected > self.memory_budget_bytes {
            return Err(DecodeError::MemoryLimitExceeded);
        }
        Ok(())
    }

    /// Removes all pictures that are neither marked for reference nor awaiting
    /// output, and drops expired weak tracking entries.
    pub fn evict_unused(&mut self) {
        self.slots
            .retain(|s| s.ref_status != RefStatus::Unused || (s.pic.output_flag && !s.outputted));
        self.prune_released();
    }

    /// Clears all reference markings (e.g. on an IDR / BLA / CRA with
    /// `NoRaslOutputFlag`) and either discards or flushes prior unoutput
    /// pictures depending on `no_output_of_prior_pics`.
    pub fn handle_irap_reset(&mut self, no_output_of_prior_pics: bool) {
        if no_output_of_prior_pics {
            self.slots.clear();
            self.prune_released();
        } else {
            self.flush_all_pending();
            for slot in &mut self.slots {
                slot.ref_status = RefStatus::Unused;
            }
            self.evict_unused();
        }
    }

    /// Finds the reference picture matching `poc` along with its status.
    #[must_use]
    pub fn find_by_poc(&self, poc: i32) -> Option<(Arc<Picture>, RefStatus)> {
        self.slots
            .iter()
            .find(|s| s.pic.poc == poc && s.ref_status != RefStatus::Unused)
            .map(|s| (Arc::clone(&s.pic), s.ref_status))
    }

    /// Finds a reference picture matching `poc_lsb` modulo `max_poc_lsb`.
    #[must_use]
    pub fn find_lt_by_lsb(&self, poc_lsb: i32, max_poc_lsb: i32) -> Option<Arc<Picture>> {
        if max_poc_lsb <= 0 {
            return None;
        }
        self.slots
            .iter()
            .find(|s| {
                s.ref_status != RefStatus::Unused
                    && s.pic.poc.rem_euclid(max_poc_lsb) == poc_lsb.rem_euclid(max_poc_lsb)
            })
            .map(|s| Arc::clone(&s.pic))
    }

    /// Marks every held picture unused for reference except those whose POC
    /// appears in `st_pocs` (short-term) or `lt_pocs` (long-term).
    pub fn mark_references(&mut self, st_pocs: &[i32], lt_pocs: &[i32]) {
        for slot in &mut self.slots {
            let poc = slot.pic.poc;
            slot.ref_status = if lt_pocs.contains(&poc) {
                RefStatus::LongTerm
            } else if st_pocs.contains(&poc) {
                RefStatus::ShortTerm
            } else {
                RefStatus::Unused
            };
        }
    }

    /// Inserts a newly decoded picture (marked short-term reference if
    /// `is_reference`), then bumps ready frames into the output queue
    /// according to `max_num_reorder_pics` and `max_dec_pic_buffering_minus1`.
    ///
    /// Enforces [`Self::memory_budget_bytes`] against all live tracked
    /// pictures before mutating DPB state.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::MemoryLimitExceeded`] when inserting `pic`
    /// would exceed the budget, or [`DecodeError::Allocation`] if internal
    /// tracking vectors cannot grow.
    pub fn insert_and_bump(
        &mut self,
        pic: Picture,
        is_reference: bool,
        max_num_reorder_pics: usize,
        max_dec_pic_buffering_minus1: usize,
    ) -> DecodeResult<()> {
        self.prune_released();
        self.check_budget_for_new_picture(pic.byte_footprint())?;
        self.slots
            .try_reserve(1)
            .map_err(|_| DecodeError::Allocation("DPB picture list"))?;
        self.tracked
            .try_reserve(1)
            .map_err(|_| DecodeError::Allocation("DPB weak tracker"))?;

        let arc = Arc::new(pic);
        self.tracked.push(Arc::downgrade(&arc));
        self.slots.push(DpbSlot {
            pic: arc,
            ref_status: if is_reference {
                RefStatus::ShortTerm
            } else {
                RefStatus::Unused
            },
            outputted: false,
        });

        let max_dpb = max_dec_pic_buffering_minus1
            .saturating_add(1)
            .min(MAX_DPB_PICTURES);
        while self.pending_output_count() > max_num_reorder_pics || self.slots.len() > max_dpb {
            if !self.bump_lowest_poc() {
                break;
            }
            // Evict newly outputted non-reference pictures before re-checking
            // the slot limit so later pictures are not bumped prematurely.
            self.evict_unused();
        }
        self.evict_unused();
        Ok(())
    }

    /// Moves all remaining unoutput pictures into the output queue in
    /// ascending POC order (called at EOS / `flush()` or before IRAP reset).
    pub fn flush_all_pending(&mut self) {
        while self.bump_lowest_poc() {}
        self.evict_unused();
    }

    /// Clears all DPB slots and queued output frames. Still-live
    /// caller-retained frames remain tracked so resetting cannot bypass the
    /// configured memory budget.
    pub fn reset(&mut self) {
        self.slots.clear();
        self.output_queue.clear();
        self.prune_released();
    }

    /// Pops the next ready output frame, if any.
    pub fn pop_frame(&mut self) -> Option<Frame> {
        self.output_queue.pop_front()
    }

    fn prune_released(&mut self) {
        self.tracked.retain(|w| w.strong_count() > 0);
    }

    /// Moves the single unoutput picture with the lowest POC to the output
    /// queue.
    fn bump_lowest_poc(&mut self) -> bool {
        let candidate = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.pic.output_flag && !s.outputted)
            .min_by_key(|(_, s)| s.pic.poc)
            .map(|(idx, _)| idx);
        let Some(idx) = candidate else {
            return false;
        };
        self.slots[idx].outputted = true;
        let frame = Frame::from_picture(Arc::clone(&self.slots[idx].pic));
        self.output_queue.push_back(frame);
        true
    }
}

fn chroma_subsampling(chroma_format_idc: u8) -> DecodeResult<(usize, usize)> {
    match chroma_format_idc {
        1 => Ok((2, 2)),
        other => Err(DecodeError::Unsupported(match other {
            0 => "monochrome (4:0:0) HEVC",
            2 => "4:2:2 HEVC",
            3 => "4:4:4 HEVC",
            _ => "unknown chroma_format_idc",
        })),
    }
}

fn try_vec<T: Clone>(len: usize, value: T, what: &'static str) -> DecodeResult<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| DecodeError::Allocation(what))?;
    out.resize(len, value);
    Ok(out)
}
