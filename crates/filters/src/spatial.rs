//! Pure-Rust crop / rotate / flip / pad kernels for every pixel layout.
//!
//! The chain always runs in the canonical order
//! `crop -> rotate -> flip -> scale -> pad`. All intermediate canvases live in
//! one reusable scratch struct and are charged against a single byte cap, so a
//! worker streaming a whole file never performs a per-frame heap allocation and
//! can never silently grow past the budget.

use std::fmt;
use std::num::NonZeroU32;

use fastconv_domain::{
    CropSpec, FlipAxis, ImageFilterChain, PadRect, ResizeAlgorithm, ResourceBudget, RgbColor,
    RotateAngle, YuvColor, YuvRange,
};

use crate::scale::{
    DEFAULT_MAX_SCALE_BUFFER_BYTES, PackedPixelFormat, PackedResizer,
    ResizeAlgorithm as KernelAlgorithm, Yuv420Resizer, resize_workspace_upper_bound,
};

/// Shared upper bound for one processor's live pixel and scratch buffers.
pub const DEFAULT_MAX_SPATIAL_BUFFER_BYTES: usize = DEFAULT_MAX_SCALE_BUFFER_BYTES;

/// Edge length of the cache-friendly tile used by the 90/270 rotations.
const ROTATE_TILE: usize = 32;

/// Failures raised by the spatial kernels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpatialError {
    /// Source dimensions or alignment were invalid.
    InvalidGeometry { reason: String },
    /// A crop was outside the source frame.
    InvalidCrop { reason: String },
    /// A pad was smaller than the frame or misaligned.
    InvalidPad { reason: String },
    /// A pixel buffer was shorter than its geometry requires.
    BufferTooSmall {
        label: &'static str,
        expected: usize,
        actual: usize,
    },
    /// A buffer would exceed the single unified memory cap.
    MemoryCapExceeded {
        label: &'static str,
        requested: usize,
        max: usize,
    },
    /// The underlying resizer rejected an input.
    ResizeFailed(String),
}

impl fmt::Display for SpatialError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidGeometry { reason } => write!(f, "invalid spatial geometry: {reason}"),
            Self::InvalidCrop { reason } => write!(f, "invalid crop: {reason}"),
            Self::InvalidPad { reason } => write!(f, "invalid pad: {reason}"),
            Self::BufferTooSmall {
                label,
                expected,
                actual,
            } => write!(
                f,
                "{label} buffer is too small: expected {expected} bytes, got {actual}"
            ),
            Self::MemoryCapExceeded {
                label,
                requested,
                max,
            } => write!(
                f,
                "{label} needs {requested} bytes, exceeding the {max}-byte spatial buffer cap"
            ),
            Self::ResizeFailed(reason) => write!(f, "resize failed: {reason}"),
        }
    }
}

impl std::error::Error for SpatialError {}

impl From<crate::scale::ScaleError> for SpatialError {
    fn from(err: crate::scale::ScaleError) -> Self {
        match err {
            crate::scale::ScaleError::ZeroDimensions => Self::InvalidGeometry {
                reason: "zero dimensions".to_owned(),
            },
            crate::scale::ScaleError::OddYuvDimensions { width, height } => Self::InvalidGeometry {
                reason: format!("odd YUV dimensions {width}x{height}"),
            },
            crate::scale::ScaleError::BufferTooSmall {
                label,
                expected,
                actual,
            } => Self::BufferTooSmall {
                label,
                expected,
                actual,
            },
            crate::scale::ScaleError::MemoryCapExceeded {
                label,
                requested,
                max,
            } => Self::MemoryCapExceeded {
                label,
                requested,
                max,
            },
            other => Self::ResizeFailed(other.to_string()),
        }
    }
}

/// Packed spatial output geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedOutput {
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// Number of valid bytes in the output buffer.
    pub byte_len: usize,
}

/// Resolved geometry of one canonical chain. `scale_width`/`scale_height` are
/// captured before `pad` enlarges the canvas: padding must only grow the
/// destination, never resample the scaled image into the final canvas.
struct ResolvedStages {
    out_width: u32,
    out_height: u32,
    scale_width: u32,
    scale_height: u32,
    crop: Option<CropSpec>,
    pad: Option<PadRect>,
}

/// All reusable canvases of one worker. Their retained capacities are charged
/// to the same single byte cap as the caller-owned destinations.
#[derive(Debug)]
struct Scratch {
    packed: [Vec<u8>; 3],
    planes: [Vec<u8>; 6],
    /// Deinterleaved NV12 chroma outputs, owned here so a frame never allocates.
    uv_out: [Vec<u8>; 2],
    /// Sum of the retained capacities of every scratch canvas.
    live: usize,
    max: usize,
}

/// The one budget shared by scratch and destinations for a single filter call.
///
/// `scratch` mirrors [`Scratch::live`] and survives across calls; `dest` holds
/// the *full retained capacity* of every caller-owned destination charged in
/// this call. Both are checked together before anything grows, so a destination
/// can no longer borrow the scratch cap's leftover budget for free.
#[derive(Debug)]
struct Budget {
    scratch: usize,
    dest: usize,
    /// Memory retained outside [`Scratch`], such as the resizer's backend
    /// images. Charged to this call's budget but never written back into
    /// [`Scratch::live`], so a later call cannot double-count it.
    external: usize,
    max: usize,
}

impl Budget {
    fn new(scratch: usize, max: usize) -> Self {
        Self {
            scratch,
            dest: 0,
            external: 0,
            max,
        }
    }

    fn live(&self) -> usize {
        self.scratch
            .saturating_add(self.dest)
            .saturating_add(self.external)
    }

    fn check(&self, extra: usize, label: &'static str) -> Result<(), SpatialError> {
        if self.live().saturating_add(extra) > self.max {
            Err(SpatialError::MemoryCapExceeded {
                label,
                requested: extra,
                max: self.max,
            })
        } else {
            Ok(())
        }
    }

    fn charge_dest(&mut self, extra: usize, label: &'static str) -> Result<(), SpatialError> {
        self.check(extra, label)?;
        self.dest = self.dest.saturating_add(extra);
        Ok(())
    }

    /// Records capacity a vector has *already* retained after a reservation.
    /// `try_reserve_exact` may keep more than the checked minimum, so the
    /// caller reconciles against the vector's real capacity instead of the
    /// pre-reservation estimate.
    fn record_scratch(&mut self, extra: usize) {
        self.scratch = self.scratch.saturating_add(extra);
    }

    fn record_dest(&mut self, extra: usize) {
        self.dest = self.dest.saturating_add(extra);
    }

    /// Reserves memory retained outside [`Scratch`] (resizer images) so every
    /// later growth in this call is checked against it too.
    fn reserve_external(&mut self, bytes: usize, label: &'static str) -> Result<(), SpatialError> {
        self.check(bytes, label)?;
        self.external = self.external.saturating_add(bytes);
        Ok(())
    }

    /// Reconciles the external reservation with what is actually retained
    /// after a resize that was itself admitted against this budget.
    fn set_external(&mut self, bytes: usize, label: &'static str) -> Result<(), SpatialError> {
        self.external = bytes;
        self.ensure_live(label)
    }

    /// Rejects a call whose retained capacity ended up above the cap.
    /// `try_reserve_exact` may keep more than the checked minimum, so growth is
    /// reconciled against the real capacity instead of silently overcommitting.
    fn ensure_live(&self, label: &'static str) -> Result<(), SpatialError> {
        if self.live() > self.max {
            Err(SpatialError::MemoryCapExceeded {
                label,
                requested: self.live(),
                max: self.max,
            })
        } else {
            Ok(())
        }
    }

    /// Charges a caller-owned destination's full retained capacity once. Later
    /// growth of that same buffer is charged incrementally by `grow_dest_vec`.
    fn register(&mut self, buffer: &mut Vec<u8>, label: &'static str) -> Result<(), SpatialError> {
        let capacity = buffer.capacity();
        self.charge_dest(capacity, label)
    }
}

/// Grows `buffer` to exactly `needed` bytes. The shared budget is checked
/// before the reservation, but only the capacity the vector actually retains
/// is charged afterwards. `Vec::try_reserve_exact(n)` reserves `n` bytes *in
/// addition* to the current length, so a reused canvas must reserve
/// `needed - len`, not `needed`, or its capacity silently doubles on every
/// frame.
fn grow_budgeted(
    buffer: &mut Vec<u8>,
    needed: usize,
    label: &'static str,
    budget: &mut Budget,
    scratch: bool,
) -> Result<(), SpatialError> {
    if buffer.len() >= needed {
        buffer.truncate(needed);
        return Ok(());
    }
    let old_capacity = buffer.capacity();
    let additional = needed.saturating_sub(old_capacity);
    // Check before reserving: charging first would leave a phantom charge
    // behind when the allocator refuses the reservation, which `Scratch::sync`
    // would then persist into the next frame.
    budget.check(additional, label)?;
    buffer
        .try_reserve_exact(needed.saturating_sub(buffer.len()))
        .map_err(|_| SpatialError::MemoryCapExceeded {
            label,
            requested: additional,
            max: budget.max,
        })?;
    // Reconcile with the capacity actually retained. `try_reserve_exact` can
    // keep more than `additional`, and a reused canvas can keep less; only the
    // delta the vector really owns may be charged to the shared budget.
    let delta = buffer.capacity().saturating_sub(old_capacity);
    if scratch {
        budget.record_scratch(delta);
    } else {
        budget.record_dest(delta);
    }
    // The allocator can hand back more than the checked minimum: refuse the
    // frame rather than use a buffer that silently overcommits the cap.
    budget.ensure_live(label)?;
    buffer.resize(needed, 0);
    Ok(())
}

fn grow_scratch_vec(
    buffer: &mut Vec<u8>,
    needed: usize,
    label: &'static str,
    budget: &mut Budget,
) -> Result<(), SpatialError> {
    grow_budgeted(buffer, needed, label, budget, true)
}

fn grow_dest_vec(
    buffer: &mut Vec<u8>,
    needed: usize,
    label: &'static str,
    budget: &mut Budget,
) -> Result<(), SpatialError> {
    grow_budgeted(buffer, needed, label, budget, false)
}

impl Scratch {
    fn new(max: usize) -> Self {
        Self {
            packed: std::array::from_fn(|_| Vec::new()),
            planes: std::array::from_fn(|_| Vec::new()),
            uv_out: std::array::from_fn(|_| Vec::new()),
            live: 0,
            max,
        }
    }

    fn grow_in(
        &mut self,
        slot: usize,
        needed: usize,
        label: &'static str,
        budget: &mut Budget,
    ) -> Result<(), SpatialError> {
        let result = grow_scratch_vec(&mut self.packed[slot], needed, label, budget);
        // Sync even on failure: a reservation that retained capacity before
        // the cap check rejected it must stay charged for the next frame.
        self.live = budget.scratch;
        result
    }

    fn grow_plane_in(
        &mut self,
        slot: usize,
        needed: usize,
        label: &'static str,
        budget: &mut Budget,
    ) -> Result<(), SpatialError> {
        let result = grow_scratch_vec(&mut self.planes[slot], needed, label, budget);
        self.live = budget.scratch;
        result
    }

    fn grow_uv_in(
        &mut self,
        slot: usize,
        needed: usize,
        label: &'static str,
        budget: &mut Budget,
    ) -> Result<(), SpatialError> {
        let result = grow_scratch_vec(&mut self.uv_out[slot], needed, label, budget);
        self.live = budget.scratch;
        result
    }

    /// Keeps the persistent counter in step with scratch-owned buffers that
    /// were borrowed out of this struct for the duration of a call.
    fn sync(&mut self, budget: &Budget) {
        self.live = budget.scratch;
    }
}

/// Reusable per-worker processor. Every canvas is owned here and regrown only
/// when a larger geometry demands it, under the single unified cap.
#[derive(Debug)]
pub struct SpatialProcessor {
    chain: ImageFilterChain,
    scratch: Scratch,
    packed_resizer: PackedResizer,
    yuv_resizer: Yuv420Resizer,
}

impl SpatialProcessor {
    /// Builds a processor for a validated image filter chain.
    #[must_use]
    pub fn new(chain: ImageFilterChain) -> Self {
        Self::with_max_bytes(chain, DEFAULT_MAX_SPATIAL_BUFFER_BYTES)
    }

    /// Builds a processor whose scratch cap comes from a validated [`ResourceBudget`].
    #[must_use]
    pub fn with_budget(chain: ImageFilterChain, budget: &ResourceBudget) -> Self {
        Self::with_max_bytes(chain, budget.max_scratch_bytes_usize())
    }

    /// Builds a processor with an explicit byte cap (used by tests).
    #[must_use]
    pub fn with_max_bytes(chain: ImageFilterChain, max_bytes: usize) -> Self {
        Self {
            chain,
            scratch: Scratch::new(max_bytes),
            packed_resizer: PackedResizer::with_max_buffer_bytes(max_bytes),
            yuv_resizer: Yuv420Resizer::with_max_buffer_bytes(max_bytes),
        }
    }

    #[must_use]
    pub const fn chain(&self) -> ImageFilterChain {
        self.chain
    }

    #[must_use]
    pub const fn max_bytes(&self) -> usize {
        self.scratch.max
    }

    /// Bytes currently retained by this worker: its reusable scratch canvases
    /// plus the resizer's backend images, which stay allocated between calls.
    ///
    /// Callers sharing one memory cap between filter memory, frame buffers and
    /// retained packets charge this live figure instead of the static
    /// [`Self::workspace_bytes`] estimate, which assumes an empty worker.
    #[must_use]
    pub fn live_scratch_bytes(&self) -> usize {
        self.scratch
            .live
            .saturating_add(self.yuv_resizer.live_backend_bytes())
    }

    #[must_use]
    pub const fn is_active(&self) -> bool {
        !self.chain.is_empty()
    }

    /// Resolves the final geometry in the canonical order.
    ///
    /// # Errors
    ///
    /// Returns [`SpatialError`] for an illegal crop, scale or pad.
    pub fn target_dimensions(
        &self,
        width: u32,
        height: u32,
        alignment: u32,
        color: YuvColor,
    ) -> Result<(u32, u32), SpatialError> {
        self.resolve_in_order(width, height, alignment, alignment, color)
            .map(|resolved| (resolved.out_width, resolved.out_height))
    }

    /// Upper bound on retained scratch bytes outside the destination, for
    /// pipeline admission.
    ///
    /// The bound follows the allocations each path actually makes instead of
    /// sizing every canvas from the final crop: the packed path keeps the
    /// source canvas plus two alternating stage canvases (and a snapshot for
    /// `pad`), while the planar path retains two plane sets even for a single
    /// stage. A scale additionally owns the resizer workspace. The destination
    /// is charged separately by the pipeline, so it is excluded here.
    #[must_use]
    pub fn workspace_bytes(
        &self,
        src_width: u32,
        src_height: u32,
        dst_width: u32,
        dst_height: u32,
    ) -> u64 {
        if !self.is_active() {
            return 0;
        }
        let cap = u64::try_from(self.scratch.max).unwrap_or(u64::MAX);
        // Resolve crop -> rotate/flip -> scale. A pad only enlarges the
        // destination, which admission charges separately.
        let crop = self
            .chain
            .crop()
            .and_then(|spec| spec.resolve(src_width, src_height, 1).ok());
        let (mut width, mut height) = crop.map_or((src_width, src_height), |rect| {
            (rect.width.get(), rect.height.get())
        });
        if let Some(rotate) = self.chain.rotate() {
            (width, height) = rotate.dimensions(width, height);
        }
        let scaled =
            self.chain.scale().is_some() || self.chain.algorithm() != ResizeAlgorithm::Lanczos3;
        if scaled {
            // A resize reads the pre-pad image; the supplied destination is
            // already padded, so it is a conservative stage bound.
            width = dst_width.max(1);
            height = dst_height.max(1);
        }
        let packed_canvas = |w: u32, h: u32| {
            u64::from(w)
                .saturating_mul(u64::from(h))
                .saturating_mul(4)
                .min(cap)
        };
        let plane_set = |w: u32, h: u32| {
            let luma = u64::from(w).saturating_mul(u64::from(h));
            let chroma = u64::from(w / 2).saturating_mul(u64::from(h / 2));
            luma.saturating_add(chroma.saturating_mul(2)).min(cap)
        };

        let stage = self.single_stage();
        let mut packed = 0_u64;
        if self.active_stage_count() > 1 {
            // Slot 0 holds the full source; slots 1/2 alternate for every
            // later stage, including the pad snapshot of the scaled image.
            packed = packed_canvas(src_width, src_height)
                .saturating_add(packed_canvas(width, height).saturating_mul(2));
        } else if stage == Some(4) {
            // A single-stage pad still snapshots its source into slot 2.
            packed = packed_canvas(src_width, src_height);
        }
        // `filter_yuv420_inner` grows all six plane slots even when only one
        // stage is active: set 0 covers the source, set 1 the stage result.
        // The NV12 entry additionally retains the two deinterleaved chroma
        // output buffers (`uv_out`), charged at destination size.
        let uv_out_pair = u64::from(dst_width.max(1) / 2)
            .saturating_mul(u64::from(dst_height.max(1) / 2))
            .saturating_mul(2);
        let planar = plane_set(src_width, src_height)
            .saturating_add(plane_set(width, height))
            .saturating_add(uv_out_pair)
            .min(cap);
        let mut total = packed.max(planar);

        if scaled {
            let workspace = resize_workspace_upper_bound(
                src_width,
                src_height,
                dst_width.max(1),
                dst_height.max(1),
                4,
                true,
                kernel_algorithm(self.chain.algorithm()),
                self.scratch.max,
            )
            .map_or(cap, |(images, coefficients)| {
                u64::try_from(images)
                    .unwrap_or(u64::MAX)
                    .saturating_add(u64::try_from(coefficients).unwrap_or(u64::MAX))
            });
            total = total.saturating_add(workspace.min(cap));
        }
        total.min(cap)
    }

    /// Number of active canonical stages, used to decide whether the worker
    /// needs alternating intermediate canvases.
    fn active_stage_count(&self) -> usize {
        usize::from(self.chain.crop().is_some())
            + usize::from(self.chain.rotate().is_some())
            + usize::from(self.chain.flip().is_some())
            + usize::from(
                self.chain.scale().is_some() || self.chain.algorithm() != ResizeAlgorithm::Lanczos3,
            )
            + usize::from(self.chain.pad().is_some())
    }

    /// Identifies a chain with exactly one active stage for the direct-to-dst
    /// path, which skips every intermediate canvas.
    fn single_stage(&self) -> Option<u8> {
        let mut slots = [0_u8; 5];
        let mut count = 0_usize;
        if self.chain.crop().is_some() {
            slots[count] = 0;
            count += 1;
        }
        if self.chain.rotate().is_some() {
            slots[count] = 1;
            count += 1;
        }
        if self.chain.flip().is_some() {
            slots[count] = 2;
            count += 1;
        }
        if self.chain.scale().is_some() || self.chain.algorithm() != ResizeAlgorithm::Lanczos3 {
            slots[count] = 3;
            count += 1;
        }
        if self.chain.pad().is_some() {
            slots[count] = 4;
            count += 1;
        }
        (count == 1).then_some(slots[0])
    }

    fn resolve_in_order(
        &self,
        src_width: u32,
        src_height: u32,
        alignment: u32,
        pad_alignment: u32,
        color: YuvColor,
    ) -> Result<ResolvedStages, SpatialError> {
        if src_width == 0 || src_height == 0 || alignment == 0 {
            return Err(SpatialError::InvalidGeometry {
                reason: format!(
                    "source {src_width}x{src_height} with alignment {alignment} is invalid"
                ),
            });
        }
        let crop = match self.chain.crop() {
            Some(spec) => Some(
                spec.resolve(src_width, src_height, alignment)
                    .map_err(|err| SpatialError::InvalidCrop {
                        reason: err.to_string(),
                    })?,
            ),
            None => None,
        };
        let (mut width, mut height) = crop.map_or((src_width, src_height), |rect| {
            (rect.width.get(), rect.height.get())
        });
        if let Some(rotate) = self.chain.rotate() {
            (width, height) = rotate.dimensions(width, height);
        }
        if let Some(scale) = self.chain.scale() {
            let resolved = scale
                .resolve(width, height, alignment, u32::MAX)
                .map_err(|err| SpatialError::InvalidGeometry {
                    reason: err.to_string(),
                })?;
            width = resolved.width().get();
            height = resolved.height().get();
        }
        // The scale result is the image the pad must embed. Capturing it here
        // keeps a later pad from turning the destination canvas into a fake
        // resize target.
        let (scale_width, scale_height) = (width, height);
        let pad = match self.chain.pad() {
            Some(spec) => Some(
                spec.resolve(width, height, pad_alignment, color.matrix, color.range)
                    .map_err(|err| SpatialError::InvalidPad {
                        reason: err.to_string(),
                    })?,
            ),
            None => None,
        };
        if let Some(rect) = pad {
            width = rect.width;
            height = rect.height;
        }
        Ok(ResolvedStages {
            out_width: width,
            out_height: height,
            scale_width,
            scale_height,
            crop,
            pad,
        })
    }

    /// Filters packed pixels into `dst` using reusable worker scratch.
    ///
    /// # Errors
    ///
    /// Returns [`SpatialError`] for malformed geometry, short input, or cap
    /// violations.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "the single-stage fast path and the multi-stage canvas rotation share one allocation-free packed pipeline"
    )]
    pub fn filter_packed(
        &mut self,
        src: &[u8],
        src_width: u32,
        src_height: u32,
        format: PackedPixelFormat,
        dst: &mut Vec<u8>,
        alignment: u32,
        color: YuvColor,
    ) -> Result<PackedOutput, SpatialError> {
        let ResolvedStages {
            out_width,
            out_height,
            scale_width,
            scale_height,
            crop,
            pad,
        } = self.resolve_in_order(src_width, src_height, alignment, alignment, color)?;
        let bpp = format.bytes_per_pixel();
        let expected = checked_bytes(src_width, src_height, bpp)?;
        if src.len() < expected {
            return Err(SpatialError::BufferTooSmall {
                label: "packed source",
                expected,
                actual: src.len(),
            });
        }
        // Padding is optional. Converting a default black pad colour for a
        // chain with no pad would reject an otherwise valid packed frame when
        // the source matrix cannot be converted, so resolve the fill only for
        // a real pad; a real pad still propagates InvalidPad here.
        let fill = match self.chain.pad() {
            Some(spec) => packed_fill(spec.color, format, color)?,
            None => [0_u8; 4],
        };
        let chain = self.chain;
        // One budget covers the retained scratch and this call's destination.
        let mut budget = Budget::new(self.scratch.live, self.max_bytes());
        budget.register(dst, "packed dst")?;
        // Single-stage chains write straight to the reusable destination: no
        // intermediate canvas, no copy of the source into worker scratch.
        if let Some(stage) = self.single_stage() {
            match stage {
                0 => {
                    let rect = crop.ok_or_else(|| SpatialError::InvalidCrop {
                        reason: "missing crop rectangle".to_owned(),
                    })?;
                    ensure_buffer(
                        dst,
                        checked_bytes(rect.width.get(), rect.height.get(), bpp)?,
                        "packed dst",
                        &mut budget,
                        false,
                    )?;
                    crop_packed(src, src_width, bpp, rect, dst);
                }
                1 => {
                    let angle = chain
                        .rotate()
                        .ok_or_else(|| SpatialError::InvalidGeometry {
                            reason: "missing rotate angle".to_owned(),
                        })?;
                    ensure_buffer(
                        dst,
                        checked_bytes(out_width, out_height, bpp)?,
                        "packed dst",
                        &mut budget,
                        false,
                    )?;
                    rotate_packed(src, src_width, src_height, bpp, angle, dst);
                }
                2 => {
                    let axis = chain.flip().ok_or_else(|| SpatialError::InvalidGeometry {
                        reason: "missing flip axis".to_owned(),
                    })?;
                    ensure_buffer(dst, expected, "packed dst", &mut budget, false)?;
                    flip_packed(src, src_width, src_height, bpp, axis, dst);
                }
                3 => {
                    self.packed_resizer.set_max_buffer_bytes(self.max_bytes());
                    // A single-stage scale writes straight to `dst`; charge its
                    // growth before the resizer allocates it.
                    let scaled_bytes = checked_bytes(out_width, out_height, bpp)?;
                    grow_dest_vec(dst, scaled_bytes, "packed scale dst", &mut budget)?;
                    self.packed_resizer.resize_into(
                        src,
                        src_width,
                        src_height,
                        format,
                        dst,
                        out_width,
                        out_height,
                        kernel_algorithm(chain.algorithm()),
                    )?;
                }
                _ => {
                    let rect = pad.ok_or_else(|| SpatialError::InvalidPad {
                        reason: "missing pad rectangle".to_owned(),
                    })?;
                    ensure_buffer(dst, expected, "packed dst", &mut budget, false)?;
                    dst[..expected].copy_from_slice(&src[..expected]);
                    self.scratch
                        .grow_in(2, expected, "packed pad snapshot", &mut budget)?;
                    pad_packed_in_place(
                        dst,
                        &mut self.scratch.packed[2],
                        src_width,
                        src_height,
                        bpp,
                        rect,
                        &fill,
                        &mut budget,
                    )?;
                }
            }
            return Ok(PackedOutput {
                width: out_width,
                height: out_height,
                byte_len: checked_bytes(out_width, out_height, bpp)?,
            });
        }
        let (mut width, mut height) = crop.map_or((src_width, src_height), |rect| {
            (rect.width.get(), rect.height.get())
        });
        // Slot 0 holds the source; slots 1 and 2 alternate for stage outputs.
        // Tracking the current slot explicitly avoids guessing from buffer
        // lengths, which would pick a stale canvas after a small crop.
        let mut current_slot = 0_usize;
        self.scratch
            .grow_in(0, expected, "packed source canvas", &mut budget)?;
        self.scratch.packed[0][..expected].copy_from_slice(&src[..expected]);

        if let Some(rect) = crop {
            let needed = checked_bytes(width, height, bpp)?;
            self.scratch
                .grow_in(1, needed, "packed crop", &mut budget)?;
            let (source, target) = self.scratch.packed.split_at_mut(1);
            crop_packed(&source[0], src_width, bpp, rect, &mut target[0]);
            current_slot = 1;
        }
        if let Some(angle) = chain.rotate() {
            let (next_width, next_height) = angle.dimensions(width, height);
            let needed = checked_bytes(next_width, next_height, bpp)?;
            let target = if current_slot == 1 { 2 } else { 1 };
            self.scratch
                .grow_in(target, needed, "packed rotate", &mut budget)?;
            let (source, destination) = packed_pair(&mut self.scratch.packed, current_slot, target);
            rotate_packed(source, width, height, bpp, angle, destination);
            current_slot = target;
            (width, height) = (next_width, next_height);
        }
        if let Some(axis) = chain.flip() {
            let needed = checked_bytes(width, height, bpp)?;
            let target = if current_slot == 1 { 2 } else { 1 };
            self.scratch
                .grow_in(target, needed, "packed flip", &mut budget)?;
            let (source, destination) = packed_pair(&mut self.scratch.packed, current_slot, target);
            flip_packed(source, width, height, bpp, axis, destination);
            current_slot = target;
        }
        let scaled = chain.scale().is_some() || chain.algorithm() != ResizeAlgorithm::Lanczos3;
        if scaled {
            let needed = checked_bytes(width, height, bpp)?;
            self.packed_resizer.set_max_buffer_bytes(self.max_bytes());
            // The resizer writes straight into `dst`; copying the source into
            // a free canvas keeps the borrow checker satisfied without a fresh
            // allocation.
            let spare = if current_slot == 1 { 2 } else { 1 };
            self.scratch
                .grow_in(spare, needed, "packed scale source", &mut budget)?;
            {
                let (source, destination) =
                    packed_pair(&mut self.scratch.packed, current_slot, spare);
                destination[..needed].copy_from_slice(&source[..needed]);
            }
            // `resize_into` grows `dst` internally. Charge that growth against
            // the same budget as the scratch canvases *before* resizing, so a
            // scaled frame cannot quietly exceed the shared cap. Already-sized
            // reused destinations only pay their incremental delta.
            let scaled_bytes = checked_bytes(scale_width, scale_height, bpp)?;
            grow_dest_vec(dst, scaled_bytes, "packed scale dst", &mut budget)?;
            self.packed_resizer.resize_into(
                &self.scratch.packed[spare][..needed],
                width,
                height,
                format,
                dst,
                scale_width,
                scale_height,
                kernel_algorithm(chain.algorithm()),
            )?;
            width = scale_width;
            height = scale_height;
        } else {
            let needed = checked_bytes(width, height, bpp)?;
            ensure_buffer(dst, needed, "packed dst", &mut budget, false)?;
            dst[..needed].copy_from_slice(&self.scratch.packed[current_slot][..needed]);
        }
        if let Some(rect) = pad {
            let needed = checked_bytes(out_width, out_height, bpp)?;
            ensure_buffer(dst, needed, "packed dst", &mut budget, false)?;
            let snapshot_len = checked_bytes(width, height, bpp)?;
            self.scratch
                .grow_in(2, snapshot_len, "packed pad snapshot", &mut budget)?;
            pad_packed_in_place(
                dst,
                &mut self.scratch.packed[2],
                width,
                height,
                bpp,
                rect,
                &fill,
                &mut budget,
            )?;
        }
        Ok(PackedOutput {
            width: out_width,
            height: out_height,
            byte_len: checked_bytes(out_width, out_height, bpp)?,
        })
    }

    /// Filters planar YUV420 into reusable destination planes.
    ///
    /// # Errors
    ///
    /// Returns [`SpatialError`] for odd geometry, short planes, a failed pad
    /// colour conversion, or a memory-cap violation.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "three planar sources and destinations plus explicit geometry, alignment and colour share one allocation-free stage pipeline"
    )]
    pub fn filter_yuv420(
        &mut self,
        src_y: &[u8],
        src_u: &[u8],
        src_v: &[u8],
        src_width: u32,
        src_height: u32,
        dst_y: &mut Vec<u8>,
        dst_u: &mut Vec<u8>,
        dst_v: &mut Vec<u8>,
        alignment: u32,
        color: YuvColor,
    ) -> Result<(u32, u32), SpatialError> {
        let mut budget = Budget::new(self.scratch.live, self.max_bytes());
        budget.register(dst_y, "YUV420 luma")?;
        budget.register(dst_u, "YUV420 chroma")?;
        budget.register(dst_v, "YUV420 chroma")?;
        self.filter_yuv420_inner(
            src_y,
            src_u,
            src_v,
            src_width,
            src_height,
            dst_y,
            dst_u,
            dst_v,
            alignment,
            color,
            &mut budget,
            false,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "three planar sources and destinations plus explicit geometry, alignment and colour share one allocation-free stage pipeline"
    )]
    fn filter_yuv420_inner(
        &mut self,
        src_y: &[u8],
        src_u: &[u8],
        src_v: &[u8],
        src_width: u32,
        src_height: u32,
        dst_y: &mut Vec<u8>,
        dst_u: &mut Vec<u8>,
        dst_v: &mut Vec<u8>,
        alignment: u32,
        color: YuvColor,
        budget: &mut Budget,
        prepared: bool,
    ) -> Result<(u32, u32), SpatialError> {
        require_even(src_width, src_height)?;
        let resolved = self.resolve_in_order(
            src_width,
            src_height,
            alignment,
            planar_pad_alignment(alignment),
            color,
        )?;
        require_even_planar_geometry(&resolved)?;
        let ResolvedStages {
            out_width,
            out_height,
            scale_width,
            scale_height,
            crop,
            pad,
        } = resolved;
        require_even(out_width, out_height)?;
        let plane_bytes = checked_bytes(src_width, src_height, 1)?;
        let chroma_bytes = checked_bytes(src_width / 2, src_height / 2, 1)?;
        if prepared {
            // The NV12 gather path already filled set 0 with the full source;
            // the borrowed slices are empty there, so validate the scratch
            // planes instead of the source slices.
            if self.scratch.planes[0].len() < plane_bytes
                || self.scratch.planes[1].len() < chroma_bytes
                || self.scratch.planes[2].len() < chroma_bytes
            {
                return Err(SpatialError::BufferTooSmall {
                    label: "prepared YUV420 planes",
                    expected: plane_bytes.saturating_add(chroma_bytes.saturating_mul(2)),
                    actual: self.scratch.planes[0]
                        .len()
                        .saturating_add(self.scratch.planes[1].len())
                        .saturating_add(self.scratch.planes[2].len()),
                });
            }
        } else if src_y.len() < plane_bytes
            || src_u.len() < chroma_bytes
            || src_v.len() < chroma_bytes
        {
            return Err(SpatialError::BufferTooSmall {
                label: "YUV420 source planes",
                expected: plane_bytes.saturating_add(chroma_bytes.saturating_mul(2)),
                actual: src_y
                    .len()
                    .saturating_add(src_u.len())
                    .saturating_add(src_v.len()),
            });
        }
        let (mut width, mut height) = crop.map_or((src_width, src_height), |rect| {
            (rect.width.get(), rect.height.get())
        });
        let rotate = self.chain.rotate();
        let rotated = rotate.map_or((width, height), |angle| angle.dimensions(width, height));
        // Grow every reusable canvas up front, before the plane sets are split
        // into independent mutable borrows. A prepared set 0 must keep its full
        // source extent so a crop can still read it; when a rotation follows a
        // crop the rotation target is set 0, so it also has to cover the swapped
        // (rotated) geometry rather than the pre-rotation geometry.
        for index in 0..6_usize {
            let set = usize::from(index >= 3);
            let plane = index % 3;
            let divisor = if plane == 0 { 1_u32 } else { 2_u32 };
            let (w, h) = if prepared && set == 0 {
                (src_width, src_height)
            } else if rotate.is_some() && (set == 1 || prepared) {
                rotated
            } else {
                (width, height)
            };
            let needed = checked_bytes(w / divisor, h / divisor, 1)?;
            self.scratch
                .grow_plane_in(index, needed, "YUV420 plane", budget)?;
        }
        let mut current_set = 0_usize;
        if prepared {
            // The NV12 gather path already filled set 0 with the full source.
            if let Some(rect) = crop {
                for plane in 0..3_usize {
                    let divisor = if plane == 0 { 1_u32 } else { 2_u32 };
                    let needed = checked_bytes(width / divisor, height / divisor, 1)?;
                    self.scratch
                        .grow_plane_in(3 + plane, needed, "YUV420 prepare crop", budget)?;
                    let (source, target) = self.scratch.planes.split_at_mut(3);
                    crop_packed(
                        &source[plane],
                        src_width / divisor,
                        1,
                        plane_crop(rect, divisor, width, height)?,
                        &mut target[plane],
                    );
                }
                current_set = 1;
            }
        } else {
            let sources = [src_y, src_u, src_v];
            for plane in 0..3_usize {
                let divisor = if plane == 0 { 1_u32 } else { 2_u32 };
                let needed = checked_bytes(width / divisor, height / divisor, 1)?;
                if let Some(rect) = crop {
                    crop_packed(
                        sources[plane],
                        src_width / divisor,
                        1,
                        plane_crop(rect, divisor, width, height)?,
                        &mut self.scratch.planes[plane],
                    );
                } else {
                    self.scratch.planes[plane][..needed].copy_from_slice(&sources[plane][..needed]);
                }
            }
        }
        if let Some(angle) = rotate {
            let (first, second) = self.scratch.planes.split_at_mut(3);
            let (from, to) = if current_set == 0 {
                (first, second)
            } else {
                (second, first)
            };
            for plane in 0..3_usize {
                let divisor = if plane == 0 { 1_u32 } else { 2_u32 };
                rotate_packed(
                    &from[plane],
                    width / divisor,
                    height / divisor,
                    1,
                    angle,
                    &mut to[plane],
                );
            }
            current_set = 1 - current_set;
            (width, height) = rotated;
        }
        if let Some(axis) = self.chain.flip() {
            let (first, second) = self.scratch.planes.split_at_mut(3);
            let (from, to) = if current_set == 0 {
                (first, second)
            } else {
                (second, first)
            };
            for plane in 0..3_usize {
                let divisor = if plane == 0 { 1_u32 } else { 2_u32 };
                flip_packed(
                    &from[plane],
                    width / divisor,
                    height / divisor,
                    1,
                    axis,
                    &mut to[plane],
                );
            }
            current_set = 1 - current_set;
        }
        let scaled =
            self.chain.scale().is_some() || self.chain.algorithm() != ResizeAlgorithm::Lanczos3;
        if scaled {
            ensure_buffer(
                dst_y,
                checked_bytes(scale_width, scale_height, 1)?,
                "YUV420 luma",
                budget,
                false,
            )?;
            ensure_buffer(
                dst_u,
                checked_bytes(scale_width / 2, scale_height / 2, 1)?,
                "YUV420 chroma",
                budget,
                prepared,
            )?;
            ensure_buffer(
                dst_v,
                checked_bytes(scale_width / 2, scale_height / 2, 1)?,
                "YUV420 chroma",
                budget,
                prepared,
            )?;
            let (first, second) = self.scratch.planes.split_at_mut(3);
            let (from, _) = if current_set == 0 {
                (first, second)
            } else {
                (second, first)
            };
            // The resizer admits its own buffers against the ceiling it is
            // given, counting the planes it reads and writes - but those
            // planes are already charged to this budget, and every other live
            // scratch buffer is not visible to it. Hand it exactly the
            // remaining room plus that overlap so the whole call, resizer
            // workspace included, stays within `budget.max`.
            let resizer_overlap = checked_bytes(width, height, 1)?
                .saturating_add(checked_bytes(width / 2, height / 2, 1)?.saturating_mul(2))
                .saturating_add(
                    dst_y
                        .capacity()
                        .max(checked_bytes(scale_width, scale_height, 1)?),
                )
                .saturating_add(dst_u.capacity().max(checked_bytes(
                    scale_width / 2,
                    scale_height / 2,
                    1,
                )?))
                .saturating_add(dst_v.capacity().max(checked_bytes(
                    scale_width / 2,
                    scale_height / 2,
                    1,
                )?));
            let resizer_cap = budget
                .max
                .saturating_sub(budget.live())
                .saturating_add(resizer_overlap)
                // The plan's charge already includes the retained images, which
                // `budget.live()` also counts: add them back exactly once.
                .saturating_add(self.yuv_resizer.live_backend_bytes());
            self.yuv_resizer.set_max_buffer_bytes(resizer_cap);
            self.yuv_resizer.resize_yuv420_into(
                &from[0],
                &from[1],
                &from[2],
                width,
                height,
                dst_y,
                dst_u,
                dst_v,
                scale_width,
                scale_height,
                kernel_algorithm(self.chain.algorithm()),
            )?;
            budget.set_external(self.yuv_resizer.live_backend_bytes(), "resizer images")?;
            if pad.is_some() {
                // Only a following pad reads the scaled planes back from
                // scratch; otherwise the resizer output in `dst` is final.
                for (index, destination) in [&mut *dst_y, &mut *dst_u, &mut *dst_v]
                    .into_iter()
                    .enumerate()
                {
                    let divisor = if index == 0 { 1_u32 } else { 2_u32 };
                    let len = checked_bytes(scale_width / divisor, scale_height / divisor, 1)?;
                    // A scale may enlarge the frame beyond every pre-scale
                    // intermediate; the retained copy must cover the scaled size.
                    self.scratch
                        .grow_plane_in(3 + index, len, "YUV420 scaled plane", budget)?;
                    self.scratch.planes[3 + index][..len].copy_from_slice(&destination[..len]);
                }
                current_set = 1;
            }
            (width, height) = (scale_width, scale_height);
        }
        if let Some(rect) = pad {
            ensure_buffer(
                dst_y,
                checked_bytes(out_width, out_height, 1)?,
                "YUV420 luma",
                budget,
                false,
            )?;
            ensure_buffer(
                dst_u,
                checked_bytes(out_width / 2, out_height / 2, 1)?,
                "YUV420 chroma",
                budget,
                prepared,
            )?;
            ensure_buffer(
                dst_v,
                checked_bytes(out_width / 2, out_height / 2, 1)?,
                "YUV420 chroma",
                budget,
                prepared,
            )?;
            let (first, second) = self.scratch.planes.split_at_mut(3);
            let (from, _) = if current_set == 0 {
                (first, second)
            } else {
                (second, first)
            };
            pad_planar(
                &mut *dst_y,
                &mut *dst_u,
                &mut *dst_v,
                &from[0],
                &from[1],
                &from[2],
                width,
                height,
                rect,
            );
        } else if !scaled
            && (!self.is_active()
                || prepared
                || current_set == 1
                || crop.is_some()
                || rotate.is_some()
                || self.chain.flip().is_some())
        {
            // An inactive chain must still honour the public copy contract:
            // the source planes are already in scratch set 0, so emit them.
            ensure_buffer(
                dst_y,
                checked_bytes(out_width, out_height, 1)?,
                "YUV420 luma",
                budget,
                false,
            )?;
            ensure_buffer(
                dst_u,
                checked_bytes(out_width / 2, out_height / 2, 1)?,
                "YUV420 chroma",
                budget,
                prepared,
            )?;
            ensure_buffer(
                dst_v,
                checked_bytes(out_width / 2, out_height / 2, 1)?,
                "YUV420 chroma",
                budget,
                prepared,
            )?;
            let len_y = checked_bytes(out_width, out_height, 1)?;
            let len_c = checked_bytes(out_width / 2, out_height / 2, 1)?;
            let (first, second) = self.scratch.planes.split_at_mut(3);
            let (from, _) = if current_set == 0 {
                (first, second)
            } else {
                (second, first)
            };
            dst_y[..len_y].copy_from_slice(&from[0][..len_y]);
            dst_u[..len_c].copy_from_slice(&from[1][..len_c]);
            dst_v[..len_c].copy_from_slice(&from[2][..len_c]);
        }
        Ok((out_width, out_height))
    }

    /// Filters interleaved NV12 by gathering it into the planar scratch path.
    ///
    /// # Errors
    ///
    /// Returns [`SpatialError`] for odd geometry, short planes, or bad pitches.
    #[allow(
        clippy::too_many_arguments,
        reason = "the NV12 entry mirrors the bounded variant's explicit geometry, planes, destination and colour"
    )]
    pub fn filter_nv12(
        &mut self,
        src_y: &[u8],
        src_uv: &[u8],
        src_width: u32,
        src_height: u32,
        src_y_pitch: usize,
        src_uv_pitch: usize,
        dst_y: &mut Vec<u8>,
        dst_uv: &mut Vec<u8>,
        alignment: u32,
        color: YuvColor,
    ) -> Result<(u32, u32), SpatialError> {
        self.filter_nv12_within(
            src_y,
            src_uv,
            src_width,
            src_height,
            src_y_pitch,
            src_uv_pitch,
            dst_y,
            dst_uv,
            alignment,
            color,
            self.max_bytes(),
        )
    }

    /// [`Self::filter_nv12`] with a hard ceiling on the retained scratch plus
    /// destination capacity this call may hold.
    ///
    /// Backends that share one memory cap between filter memory, frame buffers
    /// and retained packets pass the remaining room here, so every internal
    /// growth is checked against the shared cap before it allocates. The
    /// ceiling can only tighten the processor's own cap.
    ///
    /// # Errors
    ///
    /// Returns [`SpatialError`] for odd geometry, short planes, bad pitches, or
    /// a growth that would exceed the processor cap or `max_call_bytes`.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "NV12 plane validation, gather, shared-budget planar chain and chroma interleave stay in one allocation-free method"
    )]
    pub fn filter_nv12_within(
        &mut self,
        src_y: &[u8],
        src_uv: &[u8],
        src_width: u32,
        src_height: u32,
        src_y_pitch: usize,
        src_uv_pitch: usize,
        dst_y: &mut Vec<u8>,
        dst_uv: &mut Vec<u8>,
        alignment: u32,
        color: YuvColor,
        max_call_bytes: usize,
    ) -> Result<(u32, u32), SpatialError> {
        require_even(src_width, src_height)?;
        let resolved = self.resolve_in_order(
            src_width,
            src_height,
            alignment,
            planar_pad_alignment(alignment),
            color,
        )?;
        require_even_planar_geometry(&resolved)?;
        let width_usize = usize::try_from(src_width).unwrap_or(usize::MAX);
        let height_usize = usize::try_from(src_height).unwrap_or(usize::MAX);
        if src_y_pitch < width_usize || src_uv_pitch < width_usize {
            return Err(SpatialError::InvalidGeometry {
                reason: format!(
                    "NV12 pitches {src_y_pitch}/{src_uv_pitch} are smaller than width {src_width}"
                ),
            });
        }
        let chroma_width = width_usize / 2;
        let chroma_height = height_usize / 2;
        // Only a complete final row is required: trailing pitch padding is
        // optional, but every row the gather reads must be present. Validate
        // against the pitches before scratch is touched, or reused canvases
        // keep stale pixels from an earlier frame.
        let y_required = plane_min_bytes(height_usize, src_y_pitch, width_usize, "NV12 luma")?;
        let uv_required = plane_min_bytes(
            chroma_height,
            src_uv_pitch,
            chroma_width.saturating_mul(2),
            "NV12 chroma",
        )?;
        if src_y.len() < y_required || src_uv.len() < uv_required {
            return Err(SpatialError::BufferTooSmall {
                label: "NV12 source planes",
                expected: y_required.saturating_add(uv_required),
                actual: src_y.len().saturating_add(src_uv.len()),
            });
        }
        let mut budget = Budget::new(self.scratch.live, self.max_bytes().min(max_call_bytes));
        // The resizer's images stay allocated between calls: reserve them so
        // padding and chroma output growth are checked against the same cap.
        budget.reserve_external(self.yuv_resizer.live_backend_bytes(), "resizer images")?;
        budget.register(dst_y, "NV12 luma")?;
        budget.register(dst_uv, "NV12 chroma")?;
        let y_len = width_usize.saturating_mul(height_usize);
        let chroma_pixels = chroma_width.saturating_mul(chroma_height);
        self.scratch
            .grow_plane_in(0, y_len, "NV12 luma gather", &mut budget)?;
        self.scratch
            .grow_plane_in(1, chroma_pixels, "NV12 U gather", &mut budget)?;
        self.scratch
            .grow_plane_in(2, chroma_pixels, "NV12 V gather", &mut budget)?;
        for row in 0..usize::try_from(src_height).unwrap_or(usize::MAX) {
            let from = row.saturating_mul(src_y_pitch);
            let to = row.saturating_mul(usize::try_from(src_width).unwrap_or(usize::MAX));
            if let (Some(src_row), Some(dst_row)) = (
                src_y.get(
                    from..from.saturating_add(usize::try_from(src_width).unwrap_or(usize::MAX)),
                ),
                self.scratch.planes[0].get_mut(
                    to..to.saturating_add(usize::try_from(src_width).unwrap_or(usize::MAX)),
                ),
            ) {
                dst_row.copy_from_slice(src_row);
            }
        }
        for row in 0..chroma_height {
            for column in 0..chroma_width {
                let byte = row
                    .saturating_mul(src_uv_pitch)
                    .saturating_add(column.saturating_mul(2));
                let index = row.saturating_mul(chroma_width).saturating_add(column);
                if let Some(pair) = src_uv.get(byte..byte.saturating_add(2)) {
                    if let Some(value) = self.scratch.planes[1].get_mut(index) {
                        *value = pair[0];
                    }
                    if let Some(value) = self.scratch.planes[2].get_mut(index) {
                        *value = pair[1];
                    }
                }
            }
        }
        // Reuse tracked scratch slots for the deinterleaved chroma planes: a
        // streaming NV12 conversion must not allocate on every frame. `take`
        // moves the buffers out without allocating while keeping their
        // capacity charged to the shared budget.
        let target_chroma = checked_bytes(resolved.out_width / 2, resolved.out_height / 2, 1)?;
        self.scratch
            .grow_uv_in(0, target_chroma, "NV12 U output", &mut budget)?;
        self.scratch
            .grow_uv_in(1, target_chroma, "NV12 V output", &mut budget)?;
        let mut u_out = std::mem::take(&mut self.scratch.uv_out[0]);
        let mut v_out = std::mem::take(&mut self.scratch.uv_out[1]);
        // Restore both buffers before propagating ANY error: `?` on the planar
        // call or a later destination check would otherwise drop them while
        // their capacity stays charged to scratch.live, breaking later frames.
        let (width, height) = match self.filter_yuv420_from_scratch(
            src_width,
            src_height,
            dst_y,
            &mut u_out,
            &mut v_out,
            alignment,
            color,
            &mut budget,
        ) {
            Ok(dimensions) => dimensions,
            Err(err) => {
                self.restore_uv(u_out, v_out, &budget);
                return Err(err);
            }
        };
        let emitted = emit_nv12_chroma(dst_y, dst_uv, &u_out, &v_out, width, height, &mut budget);
        self.restore_uv(u_out, v_out, &budget);
        emitted?;
        Ok((width, height))
    }

    /// Puts both borrowed chroma buffers back and re-syncs the persistent
    /// counter. Called on every exit after the buffers are taken out.
    fn restore_uv(&mut self, u_out: Vec<u8>, v_out: Vec<u8>, budget: &Budget) {
        self.scratch.uv_out[0] = u_out;
        self.scratch.uv_out[1] = v_out;
        self.scratch.sync(budget);
    }

    /// Runs the planar chain when the source planes are already in scratch
    /// slots 0/1/2. Used by the NV12 gather path.
    #[allow(
        clippy::too_many_arguments,
        reason = "the prepared planar path mirrors the public YUV420 filter signature"
    )]
    fn filter_yuv420_from_scratch(
        &mut self,
        src_width: u32,
        src_height: u32,
        dst_y: &mut Vec<u8>,
        dst_u: &mut Vec<u8>,
        dst_v: &mut Vec<u8>,
        alignment: u32,
        color: YuvColor,
        budget: &mut Budget,
    ) -> Result<(u32, u32), SpatialError> {
        self.filter_yuv420_inner(
            &[],
            &[],
            &[],
            src_width,
            src_height,
            dst_y,
            dst_u,
            dst_v,
            alignment,
            color,
            budget,
            true,
        )
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "the deinterleaved chroma planes and two destinations need explicit geometry and the shared budget"
)]
fn emit_nv12_chroma(
    dst_y: &mut Vec<u8>,
    dst_uv: &mut Vec<u8>,
    u_out: &[u8],
    v_out: &[u8],
    width: u32,
    height: u32,
    budget: &mut Budget,
) -> Result<(), SpatialError> {
    let out_y_len = checked_bytes(width, height, 1)?;
    let out_uv_len = checked_bytes(width / 2, height / 2, 2)?;
    ensure_buffer(dst_y, out_y_len, "NV12 luma", budget, false)?;
    ensure_buffer(dst_uv, out_uv_len, "NV12 chroma", budget, false)?;
    let out_chroma_width = usize::try_from(width / 2).unwrap_or(usize::MAX);
    for row in 0..usize::try_from(height / 2).unwrap_or(usize::MAX) {
        for column in 0..out_chroma_width {
            let index = row.saturating_mul(out_chroma_width).saturating_add(column);
            let dst_index = row
                .saturating_mul(out_chroma_width.saturating_mul(2))
                .saturating_add(column.saturating_mul(2));
            if let (Some(u), Some(v), Some(pair)) = (
                u_out.get(index),
                v_out.get(index),
                dst_uv.get_mut(dst_index..dst_index.saturating_add(2)),
            ) {
                pair[0] = *u;
                pair[1] = *v;
            }
        }
    }
    Ok(())
}

fn require_even(width: u32, height: u32) -> Result<(), SpatialError> {
    if !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(SpatialError::InvalidGeometry {
            reason: format!("YUV420 requires even dimensions, got {width}x{height}"),
        });
    }
    Ok(())
}

/// Chroma is subsampled by two in both axes, so a *centred* planar pad must be
/// aligned to two pixels as well as to the caller's alignment. Taking the
/// least common multiple with 2 (no extra work for the usual power-of-two
/// alignments) also keeps a non-power-of-two caller alignment valid. Explicit
/// offsets are still validated against this alignment by `PadSpec::resolve`.
fn planar_pad_alignment(alignment: u32) -> u32 {
    if alignment.is_multiple_of(2) {
        alignment
    } else {
        alignment.saturating_mul(2)
    }
}

/// Planar 4:2:0 divides crop and pad offsets by two. An odd offset would make
/// the first output chroma row describe the wrong pair of luma rows, so every
/// geometry that feeds the division must stay 2-aligned. Packed layouts keep
/// their existing alignment-1 behaviour.
fn require_even_planar_geometry(resolved: &ResolvedStages) -> Result<(), SpatialError> {
    if let Some(rect) = resolved.crop {
        let (width, height) = (rect.width.get(), rect.height.get());
        if !width.is_multiple_of(2)
            || !height.is_multiple_of(2)
            || !rect.x.is_multiple_of(2)
            || !rect.y.is_multiple_of(2)
        {
            return Err(SpatialError::InvalidCrop {
                reason: format!(
                    "YUV420 requires even crop {width}x{height}+{}+{}",
                    rect.x, rect.y
                ),
            });
        }
    }
    require_even(resolved.scale_width, resolved.scale_height)?;
    if let Some(rect) = resolved.pad
        && (!rect.x.is_multiple_of(2) || !rect.y.is_multiple_of(2))
    {
        return Err(SpatialError::InvalidPad {
            reason: format!(
                "YUV420 requires even pad offsets, got +{}+{}",
                rect.x, rect.y
            ),
        });
    }
    Ok(())
}

/// Halves a validated crop for a chroma plane. Even geometry is guaranteed by
/// `require_even_planar_geometry`; the conversion still handles zero explicitly
/// so an illegal dimension cannot be smuggled into a `NonZeroU32` field.
fn plane_crop(
    rect: CropSpec,
    divisor: u32,
    width: u32,
    height: u32,
) -> Result<CropSpec, SpatialError> {
    Ok(CropSpec {
        width: NonZeroU32::new(width / divisor).ok_or_else(|| SpatialError::InvalidGeometry {
            reason: format!("zero chroma crop width from {width}/{divisor}"),
        })?,
        height: NonZeroU32::new(height / divisor).ok_or_else(|| SpatialError::InvalidGeometry {
            reason: format!("zero chroma crop height from {height}/{divisor}"),
        })?,
        x: rect.x / divisor,
        y: rect.y / divisor,
    })
}

/// Smallest slice length that contains every row a pitched plane gather reads:
/// the final row needs no trailing pitch padding.
fn plane_min_bytes(
    rows: usize,
    pitch: usize,
    row_bytes: usize,
    label: &'static str,
) -> Result<usize, SpatialError> {
    rows.checked_sub(1)
        .and_then(|full_rows| full_rows.checked_mul(pitch))
        .and_then(|bytes| bytes.checked_add(row_bytes))
        .ok_or_else(|| SpatialError::InvalidGeometry {
            reason: format!("{label} plane length overflows usize"),
        })
}

#[allow(
    clippy::too_many_arguments,
    reason = "three destination planes, three source planes and explicit pad geometry"
)]
fn pad_planar(
    dst_y: &mut Vec<u8>,
    dst_u: &mut Vec<u8>,
    dst_v: &mut Vec<u8>,
    source_y: &[u8],
    source_u: &[u8],
    source_v: &[u8],
    width: u32,
    height: u32,
    rect: PadRect,
) {
    let fills = [rect.y_plane, rect.u_plane, rect.v_plane];
    for (plane, (source, destination)) in [(source_y, dst_y), (source_u, dst_u), (source_v, dst_v)]
        .into_iter()
        .enumerate()
    {
        let divisor = if plane == 0 { 1_u32 } else { 2_u32 };
        let out_width = rect.width / divisor;
        let out_height = rect.height / divisor;
        let len = usize::try_from(out_width)
            .unwrap_or(usize::MAX)
            .saturating_mul(usize::try_from(out_height).unwrap_or(usize::MAX));
        destination[..len].fill(fills[plane]);
        copy_packed_into(
            source,
            width / divisor,
            height / divisor,
            1,
            rect.x / divisor,
            rect.y / divisor,
            destination,
            out_width,
        );
    }
}

fn ensure_buffer(
    buffer: &mut Vec<u8>,
    needed: usize,
    label: &'static str,
    budget: &mut Budget,
    scratch_owned: bool,
) -> Result<(), SpatialError> {
    // A destination is charged in full (via `Budget::register`) before growth.
    // The NV12 path lends scratch-owned chroma buffers to the planar chain;
    // those must keep charging the scratch side of the shared budget.
    if scratch_owned {
        grow_scratch_vec(buffer, needed, label, budget)
    } else {
        grow_dest_vec(buffer, needed, label, budget)
    }
}

/// Borrows two distinct scratch canvases at once without allocating.
fn packed_pair(packed: &mut [Vec<u8>; 3], from: usize, to: usize) -> (&[u8], &mut Vec<u8>) {
    match (from, to) {
        (0, 1) => {
            let (a, b) = packed.split_at_mut(1);
            (&a[0], &mut b[0])
        }
        (1, 0) => {
            let (a, b) = packed.split_at_mut(1);
            (&b[0], &mut a[0])
        }
        (0, 2) => {
            let (a, b) = packed.split_at_mut(2);
            (&a[0], &mut b[0])
        }
        (2, 0) => {
            let (a, b) = packed.split_at_mut(2);
            (&b[1], &mut a[0])
        }
        (1, 2) => {
            let (a, b) = packed.split_at_mut(2);
            (&a[1], &mut b[0])
        }
        (2, 1) => {
            let (a, b) = packed.split_at_mut(2);
            (&b[0], &mut a[1])
        }
        _ => {
            // Equal slots are never requested by the stage planner; the first
            // canvas is still a valid read source for the second canvas.
            let (a, b) = packed.split_at_mut(1);
            (&a[0], &mut b[0])
        }
    }
}

fn kernel_algorithm(algorithm: ResizeAlgorithm) -> KernelAlgorithm {
    match algorithm {
        ResizeAlgorithm::Bilinear => KernelAlgorithm::Bilinear,
        ResizeAlgorithm::Bicubic => KernelAlgorithm::Bicubic,
        ResizeAlgorithm::Lanczos3 => KernelAlgorithm::Lanczos3,
    }
}

fn checked_bytes(width: u32, height: u32, bpp: usize) -> Result<usize, SpatialError> {
    usize::try_from(width)
        .ok()
        .and_then(|width| {
            usize::try_from(height)
                .ok()
                .and_then(|height| width.checked_mul(height))
        })
        .and_then(|pixels| pixels.checked_mul(bpp))
        .ok_or_else(|| SpatialError::InvalidGeometry {
            reason: format!("{width}x{height} at {bpp} bytes per pixel overflows usize"),
        })
}

fn crop_packed(src: &[u8], src_width: u32, bpp: usize, rect: CropSpec, dst: &mut [u8]) {
    let src_stride = usize::try_from(src_width).unwrap_or(usize::MAX) * bpp;
    let dst_stride = usize::try_from(rect.width.get()).unwrap_or(usize::MAX) * bpp;
    let src_x = usize::try_from(rect.x).unwrap_or(usize::MAX) * bpp;
    for row in 0..usize::try_from(rect.height.get()).unwrap_or(usize::MAX) {
        let src_row = usize::try_from(rect.y).unwrap_or(usize::MAX) + row;
        let src_start = src_row.saturating_mul(src_stride).saturating_add(src_x);
        let dst_start = row.saturating_mul(dst_stride);
        if let (Some(src_slice), Some(dst_slice)) = (
            src.get(src_start..src_start.saturating_add(dst_stride)),
            dst.get_mut(dst_start..dst_start.saturating_add(dst_stride)),
        ) {
            dst_slice.copy_from_slice(src_slice);
        }
    }
}

/// Cache-friendly 90/270 rotation. Tiles bound the working set so a 4K frame
/// does not thrash the cache while writing columns of the source.
fn rotate_packed(
    src: &[u8],
    width: u32,
    height: u32,
    bpp: usize,
    angle: RotateAngle,
    dst: &mut [u8],
) {
    let width_usize = usize::try_from(width).unwrap_or(usize::MAX);
    let height_usize = usize::try_from(height).unwrap_or(usize::MAX);
    let src_stride = width_usize.saturating_mul(bpp);
    let (dst_width, dst_height) = match angle {
        RotateAngle::Deg90 | RotateAngle::Deg270 => (height_usize, width_usize),
        RotateAngle::Deg180 => (width_usize, height_usize),
    };
    let dst_stride = dst_width.saturating_mul(bpp);
    for tile_y in (0..dst_height).step_by(ROTATE_TILE) {
        for tile_x in (0..dst_width).step_by(ROTATE_TILE) {
            let y_end = (tile_y + ROTATE_TILE).min(dst_height);
            let x_end = (tile_x + ROTATE_TILE).min(dst_width);
            for out_y in tile_y..y_end {
                for out_x in tile_x..x_end {
                    let (src_x, src_y) = match angle {
                        RotateAngle::Deg90 => {
                            (out_y, height_usize.saturating_sub(1).saturating_sub(out_x))
                        }
                        RotateAngle::Deg270 => {
                            (width_usize.saturating_sub(1).saturating_sub(out_y), out_x)
                        }
                        RotateAngle::Deg180 => (
                            width_usize.saturating_sub(1).saturating_sub(out_x),
                            height_usize.saturating_sub(1).saturating_sub(out_y),
                        ),
                    };
                    let src_start = src_y
                        .saturating_mul(src_stride)
                        .saturating_add(src_x.saturating_mul(bpp));
                    let dst_start = out_y
                        .saturating_mul(dst_stride)
                        .saturating_add(out_x.saturating_mul(bpp));
                    if let (Some(src_pixel), Some(dst_pixel)) = (
                        src.get(src_start..src_start.saturating_add(bpp)),
                        dst.get_mut(dst_start..dst_start.saturating_add(bpp)),
                    ) {
                        dst_pixel.copy_from_slice(src_pixel);
                    }
                }
            }
        }
    }
}

fn flip_packed(src: &[u8], width: u32, height: u32, bpp: usize, axis: FlipAxis, dst: &mut [u8]) {
    let width_usize = usize::try_from(width).unwrap_or(usize::MAX);
    let height_usize = usize::try_from(height).unwrap_or(usize::MAX);
    let stride = width_usize.saturating_mul(bpp);
    for y in 0..height_usize {
        for x in 0..width_usize {
            let (src_x, src_y) = match axis {
                FlipAxis::Horizontal => (width_usize.saturating_sub(1).saturating_sub(x), y),
                FlipAxis::Vertical => (x, height_usize.saturating_sub(1).saturating_sub(y)),
            };
            let src_start = src_y
                .saturating_mul(stride)
                .saturating_add(src_x.saturating_mul(bpp));
            let dst_start = y
                .saturating_mul(stride)
                .saturating_add(x.saturating_mul(bpp));
            if let (Some(src_pixel), Some(dst_pixel)) = (
                src.get(src_start..src_start.saturating_add(bpp)),
                dst.get_mut(dst_start..dst_start.saturating_add(bpp)),
            ) {
                dst_pixel.copy_from_slice(src_pixel);
            }
        }
    }
}

/// Encodes the pad colour for the destination layout. RGB keeps the requested
/// channels; luma-only layouts carry luminance, otherwise a green pad would
/// write its red channel (zero) and produce a black border on L8. Packed
/// greyscale is consumed as raw luma (the NVENC image path expands L8 to RGB),
/// so it uses full-range luminance: black is byte 0, white is byte 255. Planar
/// YUV keeps the source's signalled range.
fn packed_fill(
    color: RgbColor,
    format: PackedPixelFormat,
    color_info: YuvColor,
) -> Result<[u8; 4], SpatialError> {
    match format {
        PackedPixelFormat::Rgb8 | PackedPixelFormat::Rgba8 => Ok([color.r, color.g, color.b, 255]),
        PackedPixelFormat::L8 | PackedPixelFormat::La8 => {
            let (y, _, _) = color
                .to_yuv(color_info.matrix, YuvRange::Full)
                .map_err(|err| SpatialError::InvalidPad {
                    reason: err.to_string(),
                })?;
            Ok([y, 255, 0, 0])
        }
    }
}

fn fill_packed(dst: &mut [u8], width: u32, height: u32, bpp: usize, fill: &[u8]) {
    let pixels = usize::try_from(width)
        .unwrap_or(usize::MAX)
        .saturating_mul(usize::try_from(height).unwrap_or(usize::MAX));
    for pixel in 0..pixels {
        let start = pixel.saturating_mul(bpp);
        for (offset, value) in fill.iter().enumerate().take(bpp) {
            if let Some(byte) = dst.get_mut(start.saturating_add(offset)) {
                *byte = *value;
            }
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "one source plane and one reusable destination need explicit geometry, bpp and offset"
)]
fn copy_packed_into(
    src: &[u8],
    src_width: u32,
    src_height: u32,
    bpp: usize,
    dst_x: u32,
    dst_y: u32,
    dst: &mut [u8],
    dst_width: u32,
) {
    let src_stride = usize::try_from(src_width)
        .unwrap_or(usize::MAX)
        .saturating_mul(bpp);
    let dst_stride = usize::try_from(dst_width)
        .unwrap_or(usize::MAX)
        .saturating_mul(bpp);
    let offset_x = usize::try_from(dst_x)
        .unwrap_or(usize::MAX)
        .saturating_mul(bpp);
    for row in 0..usize::try_from(src_height).unwrap_or(usize::MAX) {
        let src_start = row.saturating_mul(src_stride);
        let dst_start = usize::try_from(dst_y)
            .unwrap_or(usize::MAX)
            .saturating_add(row)
            .saturating_mul(dst_stride)
            .saturating_add(offset_x);
        if let (Some(src_slice), Some(dst_slice)) = (
            src.get(src_start..src_start.saturating_add(src_stride)),
            dst.get_mut(dst_start..dst_start.saturating_add(src_stride)),
        ) {
            dst_slice.copy_from_slice(src_slice);
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "the reusable snapshot canvas is passed explicitly so padding allocates nothing per frame"
)]
fn pad_packed_in_place(
    canvas: &mut Vec<u8>,
    snapshot: &mut [u8],
    src_width: u32,
    src_height: u32,
    bpp: usize,
    rect: PadRect,
    fill: &[u8],
    budget: &mut Budget,
) -> Result<(), SpatialError> {
    let out_width = rect.width;
    let out_height = rect.height;
    ensure_buffer(
        canvas,
        checked_bytes(out_width, out_height, bpp)?,
        "packed pad canvas",
        budget,
        false,
    )?;
    let source_len = checked_bytes(src_width, src_height, bpp)?;
    // The caller already grew the reusable snapshot under the same budget.
    // Save the pre-pad image in scratch, fill the whole destination, then copy
    // it back at the pad offset. No per-frame allocation is needed.
    snapshot[..source_len].copy_from_slice(&canvas[..source_len]);
    fill_packed(canvas, out_width, out_height, bpp, fill);
    copy_packed_into(
        snapshot, src_width, src_height, bpp, rect.x, rect.y, canvas, out_width,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        Budget, SpatialError, SpatialProcessor, checked_bytes, flip_packed, grow_budgeted,
        rotate_packed,
    };
    use fastconv_domain::{
        CropSpec, DomainError, FlipAxis, ImageFilterChain, PadSpec, ResizeAlgorithm,
        ResourceBudget, RgbColor, RotateAngle, ScaleSpec, YuvColor, YuvMatrix, YuvRange,
    };
    use std::num::NonZeroU32;

    #[test]
    fn with_budget_caps_all_scratch_canvases() -> Result<(), DomainError> {
        let budget = ResourceBudget::new(8, 8, 2, 1024 * 1024, 1024 * 1024, true)?;
        let processor = SpatialProcessor::with_budget(ImageFilterChain::default(), &budget);
        assert_eq!(processor.max_bytes(), 1024 * 1024);
        assert_eq!(
            processor.packed_resizer.max_buffer_bytes(),
            budget.max_scratch_bytes_usize()
        );
        assert_eq!(
            processor.yuv_resizer.max_buffer_bytes(),
            budget.max_scratch_bytes_usize()
        );
        assert_eq!(
            SpatialProcessor::with_budget(
                ImageFilterChain::default(),
                &ResourceBudget::mobile_preset(None, None)
            )
            .max_bytes(),
            64 * 1024 * 1024
        );
        Ok(())
    }

    fn nz(value: u32) -> NonZeroU32 {
        NonZeroU32::new(value).unwrap_or(NonZeroU32::MIN)
    }

    /// Packed L8/La8 pad colours are full-range luminance: RGB black is byte 0
    /// and RGB white is byte 255. Limited-range 16/235 would be expanded to
    /// near-black by consumers such as the NVENC image path, so tests use the
    /// literal endpoints instead of a colour conversion.
    const PACKED_BLACK: u8 = 0;
    const PACKED_WHITE: u8 = 255;

    /// A non-uniform source: a shear would change the pixel values, so an
    /// equality comparison against the unpadded chain is a real regression
    /// check rather than a geometry-only smoke test.
    fn gradient_plane(width: u32, height: u32) -> Vec<u8> {
        let stride = u64::from(width);
        (0..stride.saturating_mul(u64::from(height)))
            .map(|index| {
                let x = index % stride;
                let y = index / stride;
                let value = x
                    .saturating_mul(13)
                    .saturating_add(y.saturating_mul(7))
                    .saturating_add(11)
                    % 251;
                u8::try_from(value).unwrap_or(0)
            })
            .collect()
    }

    fn yuv420_sources(width: u32, height: u32) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        (
            gradient_plane(width, height),
            gradient_plane(width / 2, height / 2),
            gradient_plane(width / 2, height / 2)
                .into_iter()
                .map(|value| value.saturating_add(31))
                .collect(),
        )
    }

    fn black_yuv() -> Result<(u8, u8, u8), SpatialError> {
        let color = YuvColor::default();
        RgbColor::BLACK
            .to_yuv(color.matrix, color.range)
            .map_err(|err| SpatialError::InvalidPad {
                reason: err.to_string(),
            })
    }

    fn black_pad() -> Result<PadSpec, SpatialError> {
        PadSpec::parse("12x12:2:2:black").map_err(|err| SpatialError::InvalidPad {
            reason: err.to_string(),
        })
    }

    #[test]
    fn rotate_90_and_270_move_pixels_exactly() {
        let src: Vec<u8> = (0..12)
            .map(|index| u8::try_from(index).unwrap_or(0))
            .collect();
        let mut dst = vec![0_u8; 12];
        rotate_packed(&src, 4, 3, 1, RotateAngle::Deg90, &mut dst);
        assert_eq!(dst, vec![8, 4, 0, 9, 5, 1, 10, 6, 2, 11, 7, 3]);
        rotate_packed(&src, 4, 3, 1, RotateAngle::Deg270, &mut dst);
        assert_eq!(dst, vec![3, 7, 11, 2, 6, 10, 1, 5, 9, 0, 4, 8]);
    }

    #[test]
    fn flip_mirrors_rows_and_columns() {
        let src: Vec<u8> = (0..12)
            .map(|index| u8::try_from(index).unwrap_or(0))
            .collect();
        let mut dst = vec![0_u8; 12];
        flip_packed(&src, 4, 3, 1, FlipAxis::Horizontal, &mut dst);
        assert_eq!(dst, vec![3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8]);
        flip_packed(&src, 4, 3, 1, FlipAxis::Vertical, &mut dst);
        assert_eq!(dst, vec![8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3]);
    }

    #[test]
    fn combined_chain_resolves_in_canonical_order() -> Result<(), SpatialError> {
        let chain = ImageFilterChain::new(
            Some(ScaleSpec::Exact {
                width: nz(20),
                height: nz(20),
            }),
            ResizeAlgorithm::Bilinear,
        )
        .with_crop(
            CropSpec::parse("16x16+0+0").map_err(|err| SpatialError::InvalidCrop {
                reason: err.to_string(),
            })?,
        )
        .with_rotate(RotateAngle::Deg90);
        let mut processor = SpatialProcessor::new(chain);
        assert_eq!(
            processor.target_dimensions(32, 32, 1, YuvColor::default())?,
            (20, 20)
        );
        let src = vec![120_u8; 32 * 32];
        let mut dst = Vec::new();
        let output = processor.filter_packed(
            &src,
            32,
            32,
            crate::scale::PackedPixelFormat::L8,
            &mut dst,
            1,
            YuvColor::default(),
        )?;
        assert_eq!((output.width, output.height), (20, 20));
        Ok(())
    }

    #[test]
    fn crop_chain_copies_the_exact_window() -> Result<(), SpatialError> {
        let chain =
            ImageFilterChain::default().with_crop(CropSpec::parse("2x2+1+1").map_err(|err| {
                SpatialError::InvalidCrop {
                    reason: err.to_string(),
                }
            })?);
        let mut processor = SpatialProcessor::new(chain);
        let src: Vec<u8> = (0..16).collect();
        let mut dst = Vec::new();
        let output = processor.filter_packed(
            &src,
            4,
            4,
            crate::scale::PackedPixelFormat::L8,
            &mut dst,
            1,
            YuvColor::default(),
        )?;
        assert_eq!((output.width, output.height), (2, 2));
        assert_eq!(dst, vec![5, 6, 9, 10]);
        Ok(())
    }

    #[test]
    fn checked_bytes_rejects_overflow() {
        assert!(checked_bytes(u32::MAX, u32::MAX, 4).is_err());
        assert_eq!(checked_bytes(2, 3, 3).ok(), Some(18));
    }

    #[test]
    fn workspace_bytes_is_stage_aware_and_capped() -> Result<(), SpatialError> {
        let inactive = SpatialProcessor::new(ImageFilterChain::default());
        assert_eq!(inactive.workspace_bytes(1920, 1080, 1920, 1080), 0);

        let crop_only =
            ImageFilterChain::default().with_crop(CropSpec::parse("2x2+0+0").map_err(|err| {
                SpatialError::InvalidCrop {
                    reason: err.to_string(),
                }
            })?);
        let crop = SpatialProcessor::new(crop_only);
        // A single-stage crop still retains the planar source and stage plane
        // sets even though the packed fast path writes straight to the dst,
        // plus the NV12 chroma output pair (2 x 1 byte at 2x2).
        assert_eq!(crop.workspace_bytes(4, 4, 2, 2), 32);

        let scale = ImageFilterChain::new(
            Some(ScaleSpec::Exact {
                width: nz(8),
                height: nz(8),
            }),
            ResizeAlgorithm::Lanczos3,
        );
        let scale = SpatialProcessor::with_max_bytes(scale, 4096);
        let bound = scale.workspace_bytes(4, 4, 8, 8);
        assert!(bound > 0 && bound <= 4096, "unexpected scale bound {bound}");

        // Crop + scale needs alternating canvases; the cap must still hold.
        let chain = ImageFilterChain::new(
            Some(ScaleSpec::Exact {
                width: nz(8),
                height: nz(8),
            }),
            ResizeAlgorithm::Lanczos3,
        )
        .with_crop(CropSpec::parse("2x2+0+0").map_err(|err| {
            SpatialError::InvalidCrop {
                reason: err.to_string(),
            }
        })?);
        let multi = SpatialProcessor::with_max_bytes(chain, 4096);
        let bound = multi.workspace_bytes(64, 64, 8, 8);
        assert!(bound <= 4096, "uncapped multi-stage bound {bound}");
        Ok(())
    }

    #[test]
    fn workspace_bytes_charges_three_canvas_slots() -> Result<(), SpatialError> {
        let chain = ImageFilterChain::default()
            .with_crop(
                CropSpec::parse("2x2+0+0").map_err(|err| SpatialError::InvalidCrop {
                    reason: err.to_string(),
                })?,
            )
            .with_flip(FlipAxis::Horizontal);
        let processor = SpatialProcessor::with_max_bytes(chain, 4096);
        // The source canvas is still 4x4x4 = 64 bytes even though the crop
        // shrinks the image to 2x2; the two alternating stage canvases are
        // 2x2x4 = 16 bytes each, for 96 bytes in total.
        assert_eq!(processor.workspace_bytes(4, 4, 4, 4), 96);
        Ok(())
    }

    fn nv12_source(width: u32, height: u32) -> (Vec<u8>, Vec<u8>) {
        let pixels = u64::from(width).saturating_mul(u64::from(height));
        let luma = (0..pixels)
            .map(|index| u8::try_from(index).unwrap_or(0))
            .collect();
        let chroma_pixels = (u64::from(width) / 2).saturating_mul(u64::from(height) / 2);
        let mut chroma = Vec::with_capacity(usize::try_from(chroma_pixels).unwrap_or(0) * 2);
        for index in 0..chroma_pixels {
            chroma.push(u8::try_from(100_u64.saturating_add(index)).unwrap_or(0));
            chroma.push(u8::try_from(200_u64.saturating_add(index)).unwrap_or(0));
        }
        (luma, chroma)
    }

    fn run_nv12(
        chain: ImageFilterChain,
        src_width: u32,
        src_height: u32,
    ) -> Result<(u32, u32, Vec<u8>, Vec<u8>), SpatialError> {
        let mut processor = SpatialProcessor::new(chain);
        let (src_y, src_uv) = nv12_source(src_width, src_height);
        let pitch = usize::try_from(src_width).unwrap_or(usize::MAX);
        let mut dst_y = Vec::new();
        let mut dst_uv = Vec::new();
        let (width, height) = processor.filter_nv12(
            &src_y,
            &src_uv,
            src_width,
            src_height,
            pitch,
            pitch,
            &mut dst_y,
            &mut dst_uv,
            1,
            YuvColor::default(),
        )?;
        let pixels = usize::try_from(width)
            .unwrap_or(usize::MAX)
            .saturating_mul(usize::try_from(height).unwrap_or(usize::MAX));
        assert_eq!(
            dst_y.len(),
            pixels,
            "luma length must match the output geometry"
        );
        assert_eq!(
            dst_uv.len(),
            pixels / 2,
            "NV12 chroma must hold one UV pair per 2x2 block"
        );
        Ok((width, height, dst_y, dst_uv))
    }

    #[test]
    fn nv12_crop_rotate_flip_scale_and_pad_chains_run() -> Result<(), SpatialError> {
        let crop = || {
            CropSpec::parse("4x2+2+2").map_err(|err| SpatialError::InvalidCrop {
                reason: err.to_string(),
            })
        };
        let (width, height, luma, chroma) =
            run_nv12(ImageFilterChain::default().with_crop(crop()?), 8, 4)?;
        assert_eq!((width, height), (4, 2));
        // A 4:2:0 crop divides offsets by two, so odd offsets are rejected;
        // this even crop starts at luma row 2 and chroma row 1.
        assert_eq!(luma[..4], [18, 19, 20, 21]);
        // Luma row 2 is chroma row 1, so the gather must read chroma at +1
        // rather than leaving the old row-0 pixels in place.
        assert_eq!(chroma[..4], [105, 205, 106, 206]);

        for angle in [RotateAngle::Deg90, RotateAngle::Deg270] {
            let (width, height, _, _) =
                run_nv12(ImageFilterChain::default().with_rotate(angle), 8, 4)?;
            assert_eq!((width, height), (4, 8), "quarter turns must swap axes");
        }
        let (width, height, _, _) = run_nv12(
            ImageFilterChain::default().with_flip(FlipAxis::Horizontal),
            8,
            4,
        )?;
        assert_eq!((width, height), (8, 4));
        let (width, height, _, _) = run_nv12(
            ImageFilterChain::new(
                Some(ScaleSpec::Exact {
                    width: nz(4),
                    height: nz(2),
                }),
                ResizeAlgorithm::Bilinear,
            ),
            8,
            4,
        )?;
        assert_eq!((width, height), (4, 2));
        let (width, height, _, _) = run_nv12(
            ImageFilterChain::default().with_pad(PadSpec::parse("8x8:0:0").map_err(|err| {
                SpatialError::InvalidPad {
                    reason: err.to_string(),
                }
            })?),
            8,
            4,
        )?;
        assert_eq!((width, height), (8, 8));

        let combined = ImageFilterChain::new(
            Some(ScaleSpec::Exact {
                width: nz(4),
                height: nz(8),
            }),
            ResizeAlgorithm::Bilinear,
        )
        .with_crop(crop()?)
        .with_rotate(RotateAngle::Deg90)
        .with_flip(FlipAxis::Horizontal)
        .with_pad(
            PadSpec::parse("6x10:2:2").map_err(|err| SpatialError::InvalidPad {
                reason: err.to_string(),
            })?,
        );
        let (width, height, _, _) = run_nv12(combined, 8, 4)?;
        assert_eq!((width, height), (6, 10));
        Ok(())
    }

    #[test]
    fn nv12_even_crop_then_rotate_moves_luma_exactly() -> Result<(), SpatialError> {
        let chain = ImageFilterChain::default()
            .with_crop(
                CropSpec::parse("2x2+2+0").map_err(|err| SpatialError::InvalidCrop {
                    reason: err.to_string(),
                })?,
            )
            .with_rotate(RotateAngle::Deg90);
        let (width, height, luma, chroma) = run_nv12(chain, 4, 2)?;
        assert_eq!((width, height), (2, 2));
        assert_eq!(luma, vec![6, 2, 7, 3]);
        assert_eq!(chroma, vec![101, 201]);
        Ok(())
    }

    #[test]
    fn packed_scale_then_pad_never_shears_the_scaled_image() -> Result<(), SpatialError> {
        let src = gradient_plane(16, 16);
        let scale = || {
            ImageFilterChain::new(
                Some(ScaleSpec::Exact {
                    width: nz(8),
                    height: nz(8),
                }),
                ResizeAlgorithm::Bilinear,
            )
        };
        let mut reference_processor = SpatialProcessor::new(scale());
        let mut reference = Vec::new();
        let reference_out = reference_processor.filter_packed(
            &src,
            16,
            16,
            crate::scale::PackedPixelFormat::L8,
            &mut reference,
            1,
            YuvColor::default(),
        )?;
        assert_eq!((reference_out.width, reference_out.height), (8, 8));

        let mut processor = SpatialProcessor::new(scale().with_pad(black_pad()?));
        let mut dst = Vec::new();
        let output = processor.filter_packed(
            &src,
            16,
            16,
            crate::scale::PackedPixelFormat::L8,
            &mut dst,
            1,
            YuvColor::default(),
        )?;
        assert_eq!((output.width, output.height), (12, 12));
        assert_eq!(dst.len(), 12 * 12);

        for y in 0..12_u32 {
            for x in 0..12_u32 {
                let index = usize::try_from(y * 12 + x).unwrap_or(usize::MAX);
                if (2..10).contains(&x) && (2..10).contains(&y) {
                    let reference_index =
                        usize::try_from((y - 2) * 8 + (x - 2)).unwrap_or(usize::MAX);
                    assert_eq!(
                        dst[index], reference[reference_index],
                        "interior pixel ({x},{y}) must match scaling alone"
                    );
                } else {
                    assert_eq!(
                        dst[index], PACKED_BLACK,
                        "border pixel ({x},{y}) must use the full-range pad colour"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn packed_crop_rotate_flip_scale_pad_never_shears_the_scaled_image() -> Result<(), SpatialError>
    {
        let src = gradient_plane(8, 8);
        let chain = |pad: bool| -> Result<ImageFilterChain, SpatialError> {
            let crop = CropSpec::parse("4x4+2+2").map_err(|err| SpatialError::InvalidCrop {
                reason: err.to_string(),
            })?;
            let mut chain = ImageFilterChain::new(
                Some(ScaleSpec::Exact {
                    width: nz(2),
                    height: nz(2),
                }),
                ResizeAlgorithm::Bilinear,
            )
            .with_crop(crop)
            .with_rotate(RotateAngle::Deg90)
            .with_flip(FlipAxis::Horizontal);
            if pad {
                chain = chain.with_pad(PadSpec::parse("4x4:1:1:black").map_err(|err| {
                    SpatialError::InvalidPad {
                        reason: err.to_string(),
                    }
                })?);
            }
            Ok(chain)
        };
        let filter = |processor: &mut SpatialProcessor, dst: &mut Vec<u8>| {
            processor.filter_packed(
                &src,
                8,
                8,
                crate::scale::PackedPixelFormat::L8,
                dst,
                1,
                YuvColor::default(),
            )
        };
        let mut reference_processor = SpatialProcessor::new(chain(false)?);
        let mut reference = Vec::new();
        let reference_out = filter(&mut reference_processor, &mut reference)?;
        assert_eq!((reference_out.width, reference_out.height), (2, 2));

        let mut processor = SpatialProcessor::new(chain(true)?);
        let mut dst = Vec::new();
        let output = filter(&mut processor, &mut dst)?;
        assert_eq!((output.width, output.height), (4, 4));

        for y in 0..4_u32 {
            for x in 0..4_u32 {
                let index = usize::try_from(y * 4 + x).unwrap_or(usize::MAX);
                if (1..3).contains(&x) && (1..3).contains(&y) {
                    let reference_index =
                        usize::try_from((y - 1) * 2 + (x - 1)).unwrap_or(usize::MAX);
                    assert_eq!(
                        dst[index], reference[reference_index],
                        "interior pixel ({x},{y}) must match scaling alone"
                    );
                } else {
                    assert_eq!(
                        dst[index], PACKED_BLACK,
                        "border pixel ({x},{y}) must use the full-range pad colour"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn yuv420_scale_then_pad_never_shears_the_scaled_planes() -> Result<(), SpatialError> {
        let (src_y, src_u, src_v) = yuv420_sources(16, 16);
        let (pad_y, pad_u, pad_v) = black_yuv()?;
        let scale = || {
            ImageFilterChain::new(
                Some(ScaleSpec::Exact {
                    width: nz(8),
                    height: nz(8),
                }),
                ResizeAlgorithm::Bilinear,
            )
        };

        let mut reference_processor = SpatialProcessor::new(scale());
        let (mut reference_y, mut reference_u, mut reference_v) =
            (Vec::new(), Vec::new(), Vec::new());
        let reference_out = reference_processor.filter_yuv420(
            &src_y,
            &src_u,
            &src_v,
            16,
            16,
            &mut reference_y,
            &mut reference_u,
            &mut reference_v,
            1,
            YuvColor::default(),
        )?;
        assert_eq!(reference_out, (8, 8));

        let mut processor = SpatialProcessor::new(scale().with_pad(black_pad()?));
        let (mut dst_y, mut dst_u, mut dst_v) = (Vec::new(), Vec::new(), Vec::new());
        let output = processor.filter_yuv420(
            &src_y,
            &src_u,
            &src_v,
            16,
            16,
            &mut dst_y,
            &mut dst_u,
            &mut dst_v,
            1,
            YuvColor::default(),
        )?;
        assert_eq!(output, (12, 12));

        for y in 0..12_u32 {
            for x in 0..12_u32 {
                let index = usize::try_from(y * 12 + x).unwrap_or(usize::MAX);
                if (2..10).contains(&x) && (2..10).contains(&y) {
                    let reference_index =
                        usize::try_from((y - 2) * 8 + (x - 2)).unwrap_or(usize::MAX);
                    assert_eq!(
                        dst_y[index], reference_y[reference_index],
                        "interior luma ({x},{y}) must match scaling alone"
                    );
                } else {
                    assert_eq!(
                        dst_y[index], pad_y,
                        "border luma ({x},{y}) must be the pad colour"
                    );
                }
            }
        }
        for y in 0..6_u32 {
            for x in 0..6_u32 {
                let index = usize::try_from(y * 6 + x).unwrap_or(usize::MAX);
                if (1..5).contains(&x) && (1..5).contains(&y) {
                    let reference_index =
                        usize::try_from((y - 1) * 4 + (x - 1)).unwrap_or(usize::MAX);
                    assert_eq!(
                        dst_u[index], reference_u[reference_index],
                        "interior U ({x},{y}) must match scaling alone"
                    );
                    assert_eq!(
                        dst_v[index], reference_v[reference_index],
                        "interior V ({x},{y}) must match scaling alone"
                    );
                } else {
                    assert_eq!(
                        dst_u[index], pad_u,
                        "border U ({x},{y}) must be the pad colour"
                    );
                    assert_eq!(
                        dst_v[index], pad_v,
                        "border V ({x},{y}) must be the pad colour"
                    );
                }
            }
        }
        Ok(())
    }

    fn run_nv12_scale_chain(
        chain: ImageFilterChain,
        luma: &[u8],
        chroma: &[u8],
    ) -> Result<(u32, u32, Vec<u8>, Vec<u8>), SpatialError> {
        let mut processor = SpatialProcessor::new(chain);
        let mut dst_y = Vec::new();
        let mut dst_uv = Vec::new();
        let (width, height) = processor.filter_nv12(
            luma,
            chroma,
            16,
            16,
            16,
            16,
            &mut dst_y,
            &mut dst_uv,
            1,
            YuvColor::default(),
        )?;
        Ok((width, height, dst_y, dst_uv))
    }

    #[test]
    fn nv12_scale_then_pad_never_shears_the_scaled_planes() -> Result<(), SpatialError> {
        let (src_y, src_u, src_v) = yuv420_sources(16, 16);
        let mut nv12_chroma = Vec::with_capacity(src_u.len().saturating_mul(2));
        for index in 0..src_u.len() {
            nv12_chroma.push(src_u[index]);
            nv12_chroma.push(src_v[index]);
        }
        let (pad_y, pad_u, pad_v) = black_yuv()?;
        let scale = || {
            ImageFilterChain::new(
                Some(ScaleSpec::Exact {
                    width: nz(8),
                    height: nz(8),
                }),
                ResizeAlgorithm::Bilinear,
            )
        };

        let (reference_width, reference_height, reference_y, reference_uv) =
            run_nv12_scale_chain(scale(), &src_y, &nv12_chroma)?;
        assert_eq!((reference_width, reference_height), (8, 8));
        let (width, height, dst_y, dst_uv) =
            run_nv12_scale_chain(scale().with_pad(black_pad()?), &src_y, &nv12_chroma)?;
        assert_eq!((width, height), (12, 12));

        for y in 0..12_u32 {
            for x in 0..12_u32 {
                let index = usize::try_from(y * 12 + x).unwrap_or(usize::MAX);
                if (2..10).contains(&x) && (2..10).contains(&y) {
                    let reference_index =
                        usize::try_from((y - 2) * 8 + (x - 2)).unwrap_or(usize::MAX);
                    assert_eq!(
                        dst_y[index], reference_y[reference_index],
                        "interior luma ({x},{y}) must match scaling alone"
                    );
                } else {
                    assert_eq!(
                        dst_y[index], pad_y,
                        "border luma ({x},{y}) must be the pad colour"
                    );
                }
            }
        }
        for y in 0..6_u32 {
            for x in 0..6_u32 {
                let index = usize::try_from(y * 6 + x).unwrap_or(usize::MAX);
                let dst_index = index.saturating_mul(2);
                if (1..5).contains(&x) && (1..5).contains(&y) {
                    let reference_index =
                        usize::try_from(((y - 1) * 4 + (x - 1)) * 2).unwrap_or(usize::MAX);
                    assert_eq!(
                        &dst_uv[dst_index..dst_index.saturating_add(2)],
                        &reference_uv[reference_index..reference_index.saturating_add(2)],
                        "interior UV ({x},{y}) must match scaling alone"
                    );
                } else {
                    assert_eq!(
                        &dst_uv[dst_index..dst_index.saturating_add(2)],
                        &[pad_u, pad_v],
                        "border UV ({x},{y}) must be the pad colour"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn reused_processor_accounts_exactly_under_one_cap() -> Result<(), SpatialError> {
        let max = 64 * 1024;
        let chain = ImageFilterChain::default()
            .with_crop(
                CropSpec::parse("2x2+0+0").map_err(|err| SpatialError::InvalidCrop {
                    reason: err.to_string(),
                })?,
            )
            .with_flip(FlipAxis::Horizontal);
        let mut processor = SpatialProcessor::with_max_bytes(chain, max);
        for size in [4_u32, 8, 16, 32, 64] {
            let pixels = usize::try_from(size).unwrap_or(usize::MAX).pow(2);
            let src = vec![7_u8; pixels];
            let mut dst = Vec::new();
            processor.filter_packed(
                &src,
                size,
                size,
                crate::scale::PackedPixelFormat::L8,
                &mut dst,
                1,
                YuvColor::default(),
            )?;
            let accounted = processor
                .scratch
                .packed
                .iter()
                .chain(processor.scratch.planes.iter())
                .chain(processor.scratch.uv_out.iter())
                .map(std::vec::Vec::capacity)
                .sum::<usize>();
            assert_eq!(processor.scratch.live, accounted);
            assert!(processor.scratch.live <= max, "live exceeded the cap");
        }

        // An oversized frame is rejected instead of silently exceeding the cap.
        let tight_chain = ImageFilterChain::default().with_flip(FlipAxis::Horizontal);
        let mut tight = SpatialProcessor::with_max_bytes(tight_chain, 512);
        let src = vec![0_u8; 64 * 64];
        let mut dst = Vec::new();
        assert!(matches!(
            tight.filter_packed(
                &src,
                64,
                64,
                crate::scale::PackedPixelFormat::L8,
                &mut dst,
                1,
                YuvColor::default(),
            ),
            Err(SpatialError::MemoryCapExceeded { .. })
        ));
        assert!(tight.scratch.live <= 512);
        Ok(())
    }

    #[test]
    fn packed_l8_pad_uses_luminance_instead_of_the_red_channel() -> Result<(), SpatialError> {
        let pad = PadSpec::parse("6x6:1:1:#00FF00").map_err(|err| SpatialError::InvalidPad {
            reason: err.to_string(),
        })?;
        let mut processor = SpatialProcessor::new(ImageFilterChain::default().with_pad(pad));
        let src = vec![90_u8; 4 * 4];
        let mut dst = Vec::new();
        let output = processor.filter_packed(
            &src,
            4,
            4,
            crate::scale::PackedPixelFormat::L8,
            &mut dst,
            1,
            YuvColor::default(),
        )?;
        assert_eq!((output.width, output.height), (6, 6));
        // Packed greyscale pad colours use full-range luminance regardless of
        // the source's signalled (limited) range.
        let expected = RgbColor::parse("#00FF00")
            .map_err(|err| SpatialError::InvalidPad {
                reason: err.to_string(),
            })?
            .to_yuv(YuvMatrix::Bt601, YuvRange::Full)
            .map_err(|err| SpatialError::InvalidPad {
                reason: err.to_string(),
            })?
            .0;
        assert_ne!(expected, 0, "green must not pad L8 with black");
        for y in 0..6_usize {
            for x in 0..6_usize {
                let index = y * 6 + x;
                let expected_pixel = if (1..5).contains(&x) && (1..5).contains(&y) {
                    90
                } else {
                    expected
                };
                assert_eq!(dst[index], expected_pixel, "pixel ({x},{y})");
            }
        }
        Ok(())
    }

    #[test]
    fn inactive_yuv420_chain_copies_every_plane() -> Result<(), SpatialError> {
        let (src_y, src_u, src_v) = yuv420_sources(4, 4);
        let mut processor = SpatialProcessor::new(ImageFilterChain::default());
        let (mut dst_y, mut dst_u, mut dst_v) = (Vec::new(), Vec::new(), Vec::new());
        let output = processor.filter_yuv420(
            &src_y,
            &src_u,
            &src_v,
            4,
            4,
            &mut dst_y,
            &mut dst_u,
            &mut dst_v,
            1,
            YuvColor::default(),
        )?;
        assert_eq!(output, (4, 4));
        assert_eq!(dst_y, src_y);
        assert_eq!(dst_u, src_u);
        assert_eq!(dst_v, src_v);
        Ok(())
    }

    #[test]
    fn nv12_rejects_incomplete_pitched_planes_before_touching_scratch() -> Result<(), SpatialError>
    {
        let (src_y, src_uv) = nv12_source(4, 4);
        let mut processor = SpatialProcessor::new(ImageFilterChain::default());
        // A 16-byte luma slice passes a naive tight-length check but only
        // covers two of the four rows when the pitch is 8.
        let short_y = src_y[..16].to_vec();
        let mut padded_uv = src_uv.clone();
        padded_uv.resize(12, 0);
        let mut dst_y = Vec::new();
        let mut dst_uv = Vec::new();
        assert!(matches!(
            processor.filter_nv12(
                &short_y,
                &padded_uv,
                4,
                4,
                8,
                8,
                &mut dst_y,
                &mut dst_uv,
                1,
                YuvColor::default(),
            ),
            Err(SpatialError::BufferTooSmall { .. })
        ));
        // Reused scratch must still be pristine: a valid frame converts fully.
        let (mut valid_y, mut valid_uv) = (Vec::new(), Vec::new());
        assert_eq!(
            processor.filter_nv12(
                &src_y,
                &src_uv,
                4,
                4,
                4,
                4,
                &mut valid_y,
                &mut valid_uv,
                1,
                YuvColor::default(),
            )?,
            (4, 4)
        );
        assert_eq!(valid_y.len(), 16);
        assert_eq!(valid_uv.len(), 8);
        Ok(())
    }

    #[test]
    fn nv12_restores_chroma_scratch_after_a_destination_error() {
        let (src_y, src_uv) = nv12_source(4, 4);
        // Scratch needs 6 planes (16+4+4 twice) + two 4-byte chroma outputs =
        // 56 bytes; the destination needs another 24, so 64 admits scratch and
        // rejects the destination.
        let cap = 64;
        let mut processor = SpatialProcessor::with_max_bytes(ImageFilterChain::default(), cap);
        for _ in 0..2 {
            let mut dst_y = Vec::new();
            let mut dst_uv = Vec::new();
            assert!(matches!(
                processor.filter_nv12(
                    &src_y,
                    &src_uv,
                    4,
                    4,
                    4,
                    4,
                    &mut dst_y,
                    &mut dst_uv,
                    1,
                    YuvColor::default(),
                ),
                Err(SpatialError::MemoryCapExceeded { .. })
            ));
            let accounted = processor
                .scratch
                .packed
                .iter()
                .chain(processor.scratch.planes.iter())
                .chain(processor.scratch.uv_out.iter())
                .map(std::vec::Vec::capacity)
                .sum::<usize>();
            assert_eq!(processor.scratch.live, accounted);
            assert!(processor.scratch.live <= cap);
        }
    }

    /// Runs one bounded NV12 call on a fresh worker and returns the result,
    /// the peak retained bytes (scratch plus destination) and the retained
    /// chroma output pair.
    fn run_bounded_nv12(
        chain: ImageFilterChain,
        src_y: &[u8],
        src_uv: &[u8],
        width: u32,
        height: u32,
        max_call: usize,
    ) -> (Result<(u32, u32), SpatialError>, usize, usize) {
        let mut processor = SpatialProcessor::with_max_bytes(chain, 1 << 20);
        let pitch = usize::try_from(width).unwrap_or(usize::MAX);
        let mut dst_y = Vec::new();
        let mut dst_uv = Vec::new();
        let result = processor.filter_nv12_within(
            src_y,
            src_uv,
            width,
            height,
            pitch,
            pitch,
            &mut dst_y,
            &mut dst_uv,
            1,
            YuvColor::default(),
            max_call,
        );
        let accounted = processor
            .scratch
            .packed
            .iter()
            .chain(processor.scratch.planes.iter())
            .chain(processor.scratch.uv_out.iter())
            .map(std::vec::Vec::capacity)
            .sum::<usize>();
        assert_eq!(
            processor.live_scratch_bytes(),
            accounted.saturating_add(processor.yuv_resizer.live_backend_bytes()),
            "the live counter must charge every retained scratch canvas and resizer image"
        );
        let chroma_pair = processor.scratch.uv_out[0]
            .capacity()
            .saturating_add(processor.scratch.uv_out[1].capacity());
        let held = processor
            .live_scratch_bytes()
            .saturating_add(dst_y.capacity())
            .saturating_add(dst_uv.capacity());
        (result, held, chroma_pair)
    }

    #[test]
    fn bounded_nv12_call_keeps_scratch_and_chroma_pair_under_the_shared_cap()
    -> Result<(), SpatialError> {
        let chain = ImageFilterChain::default()
            .with_crop(
                CropSpec::parse("8x8+0+0").map_err(|err| SpatialError::InvalidCrop {
                    reason: err.to_string(),
                })?,
            )
            .with_flip(FlipAxis::Horizontal);
        let (src_y, src_uv) = nv12_source(16, 16);
        // A generous ceiling measures the exact peak a real call retains.
        let (admitted, peak, chroma_pair) =
            run_bounded_nv12(chain, &src_y, &src_uv, 16, 16, 1 << 20);
        assert_eq!(admitted?, (8, 8));
        assert!(
            chroma_pair > 0,
            "the deinterleaved NV12 chroma output pair must be charged"
        );
        // The exact peak is admitted...
        let (at_peak, held, _) = run_bounded_nv12(chain, &src_y, &src_uv, 16, 16, peak);
        assert_eq!(at_peak?, (8, 8));
        assert!(held <= peak, "retained {held} exceeded the peak {peak}");
        // ...and one byte less is rejected instead of overcommitting.
        let tight = peak.saturating_sub(1);
        let (over, held_over, _) = run_bounded_nv12(chain, &src_y, &src_uv, 16, 16, tight);
        assert!(matches!(over, Err(SpatialError::MemoryCapExceeded { .. })));
        assert!(
            held_over <= tight,
            "a rejected call retained {held_over} bytes above the {tight}-byte cap"
        );
        Ok(())
    }

    #[test]
    fn bounded_nv12_call_charges_scratch_retained_by_a_larger_frame() -> Result<(), SpatialError> {
        let chain = ImageFilterChain::default().with_flip(FlipAxis::Horizontal);
        let mut processor = SpatialProcessor::with_max_bytes(chain, 1 << 20);
        let (big_y, big_uv) = nv12_source(64, 64);
        let (mut big_dst_y, mut big_dst_uv) = (Vec::new(), Vec::new());
        processor.filter_nv12(
            &big_y,
            &big_uv,
            64,
            64,
            64,
            64,
            &mut big_dst_y,
            &mut big_dst_uv,
            1,
            YuvColor::default(),
        )?;
        let retained = processor.live_scratch_bytes();
        let (small_y, small_uv) = nv12_source(8, 8);
        let estimate = usize::try_from(processor.workspace_bytes(8, 8, 8, 8)).unwrap_or(usize::MAX);
        assert!(
            retained > estimate,
            "retained {retained} must exceed the empty-worker estimate {estimate}"
        );
        let mut dst_y = Vec::new();
        let mut dst_uv = Vec::new();
        // The static estimate fits easily, but the worker still holds the
        // larger frame's scratch: the call is rejected, never overcommitted.
        assert!(matches!(
            processor.filter_nv12_within(
                &small_y,
                &small_uv,
                8,
                8,
                8,
                8,
                &mut dst_y,
                &mut dst_uv,
                1,
                YuvColor::default(),
                retained.saturating_sub(1),
            ),
            Err(SpatialError::MemoryCapExceeded { .. })
        ));
        assert!(processor.live_scratch_bytes() <= retained);
        // With room for the retained scratch the same frame succeeds.
        processor.filter_nv12_within(
            &small_y,
            &small_uv,
            8,
            8,
            8,
            8,
            &mut dst_y,
            &mut dst_uv,
            1,
            YuvColor::default(),
            retained.saturating_add(estimate).saturating_add(1024),
        )?;
        Ok(())
    }

    #[test]
    fn bounded_nv12_scale_respects_the_call_ceiling() -> Result<(), SpatialError> {
        // Scale plus pad: the pad's later growth must fit the budget that the
        // retained resizer images already count against.
        let chain = || -> Result<ImageFilterChain, SpatialError> {
            Ok(ImageFilterChain::new(
                Some(ScaleSpec::Exact {
                    width: nz(8),
                    height: nz(6),
                }),
                ResizeAlgorithm::Lanczos3,
            )
            .with_pad(PadSpec::parse("12x10:2:2:black").map_err(|err| {
                SpatialError::InvalidPad {
                    reason: err.to_string(),
                }
            })?))
        };
        let (src_y, src_uv) = nv12_source(16, 16);
        // The resizer's convolution workspace is admitted against this call's
        // remaining room, so the smallest admitted ceiling is the real peak.
        let (mut low, mut high) = (0_usize, 1_usize << 20);
        while low < high {
            let mid = low.saturating_add(high) / 2;
            let (result, _, _) = run_bounded_nv12(chain()?, &src_y, &src_uv, 16, 16, mid);
            if result.is_ok() {
                high = mid;
            } else {
                low = mid.saturating_add(1);
            }
        }
        let (admitted, held, _) = run_bounded_nv12(chain()?, &src_y, &src_uv, 16, 16, low);
        admitted?;
        assert!(
            held <= low,
            "a successful call retained {held} bytes above the {low}-byte ceiling"
        );
        let (rejected, held, _) =
            run_bounded_nv12(chain()?, &src_y, &src_uv, 16, 16, low.saturating_sub(1));
        assert!(matches!(
            rejected,
            Err(SpatialError::MemoryCapExceeded { .. })
        ));
        assert!(held < low, "a rejected call retained {held} bytes");
        Ok(())
    }

    #[test]
    fn live_scratch_bytes_includes_retained_resizer_images() -> Result<(), SpatialError> {
        let chain = ImageFilterChain::new(
            Some(ScaleSpec::Exact {
                width: nz(8),
                height: nz(6),
            }),
            ResizeAlgorithm::Lanczos3,
        );
        let mut processor = SpatialProcessor::with_max_bytes(chain, 1 << 20);
        let (src_y, src_uv) = nv12_source(16, 16);
        let (mut dst_y, mut dst_uv) = (Vec::new(), Vec::new());
        processor.filter_nv12(
            &src_y,
            &src_uv,
            16,
            16,
            16,
            16,
            &mut dst_y,
            &mut dst_uv,
            1,
            YuvColor::default(),
        )?;
        assert!(
            processor.yuv_resizer.live_backend_bytes() > 0,
            "a scaled call retains backend images"
        );
        assert!(
            processor.live_scratch_bytes() >= processor.yuv_resizer.live_backend_bytes(),
            "live accounting must include the retained resizer images"
        );
        Ok(())
    }

    #[test]
    fn bounded_nv12_reused_worker_charges_retained_resizer_images() -> Result<(), SpatialError> {
        let chain = ImageFilterChain::new(
            Some(ScaleSpec::Exact {
                width: nz(16),
                height: nz(16),
            }),
            ResizeAlgorithm::Lanczos3,
        );
        let mut processor = SpatialProcessor::with_max_bytes(chain, 1 << 20);
        let (big_y, big_uv) = nv12_source(32, 32);
        let (mut dy, mut duv) = (Vec::new(), Vec::new());
        processor.filter_nv12(
            &big_y,
            &big_uv,
            32,
            32,
            32,
            32,
            &mut dy,
            &mut duv,
            1,
            YuvColor::default(),
        )?;
        let retained = processor.live_scratch_bytes();
        assert!(processor.yuv_resizer.live_backend_bytes() > 0);
        // A reused worker starts the next call already holding those images:
        // a ceiling one byte below them is rejected before any growth.
        let (small_y, small_uv) = nv12_source(8, 8);
        let (mut sy, mut suv) = (Vec::new(), Vec::new());
        assert!(matches!(
            processor.filter_nv12_within(
                &small_y,
                &small_uv,
                8,
                8,
                8,
                8,
                &mut sy,
                &mut suv,
                1,
                YuvColor::default(),
                retained.saturating_sub(1),
            ),
            Err(SpatialError::MemoryCapExceeded { .. })
        ));
        // With room under the ceiling the same call succeeds and stays inside.
        let ceiling = 1_usize << 20;
        let (mut sy2, mut suv2) = (Vec::new(), Vec::new());
        processor.filter_nv12_within(
            &small_y,
            &small_uv,
            8,
            8,
            8,
            8,
            &mut sy2,
            &mut suv2,
            1,
            YuvColor::default(),
            ceiling,
        )?;
        assert!(
            processor
                .live_scratch_bytes()
                .saturating_add(sy2.capacity())
                .saturating_add(suv2.capacity())
                <= ceiling
        );
        Ok(())
    }

    #[test]
    fn packed_pad_charges_scratch_and_destination_under_one_cap() -> Result<(), SpatialError> {
        let pad = PadSpec::parse("8x8:0:0:black").map_err(|err| SpatialError::InvalidPad {
            reason: err.to_string(),
        })?;
        let chain = ImageFilterChain::default().with_pad(pad);
        let src = vec![7_u8; 16];
        // 16-byte snapshot + 64-byte destination cannot fit under 64 bytes.
        let mut tight = SpatialProcessor::with_max_bytes(chain, 64);
        let mut dst = Vec::new();
        assert!(matches!(
            tight.filter_packed(
                &src,
                4,
                4,
                crate::scale::PackedPixelFormat::L8,
                &mut dst,
                1,
                YuvColor::default(),
            ),
            Err(SpatialError::MemoryCapExceeded { .. })
        ));
        // The same pad succeeds when the budget covers both, even with a
        // destination whose capacity is reused across frames.
        let mut roomy = SpatialProcessor::with_max_bytes(chain, 80);
        let mut reused = vec![7_u8; 64];
        for _ in 0..2 {
            let output = roomy.filter_packed(
                &src,
                4,
                4,
                crate::scale::PackedPixelFormat::L8,
                &mut reused,
                1,
                YuvColor::default(),
            )?;
            assert_eq!((output.width, output.height), (8, 8));
        }
        Ok(())
    }

    #[test]
    fn nv12_rejects_odd_planar_geometry() -> Result<(), SpatialError> {
        let (src_y, src_uv) = nv12_source(8, 4);
        let check = |chain: ImageFilterChain| -> Result<(), SpatialError> {
            let mut processor = SpatialProcessor::new(chain);
            let mut dst_y = Vec::new();
            let mut dst_uv = Vec::new();
            assert!(
                processor
                    .filter_nv12(
                        &src_y,
                        &src_uv,
                        8,
                        4,
                        8,
                        8,
                        &mut dst_y,
                        &mut dst_uv,
                        1,
                        YuvColor::default(),
                    )
                    .is_err()
            );
            Ok(())
        };
        let odd_offset = CropSpec::parse("4x2+2+1").map_err(|err| SpatialError::InvalidCrop {
            reason: err.to_string(),
        })?;
        check(ImageFilterChain::default().with_crop(odd_offset))?;
        let odd_size = CropSpec::parse("3x2+0+0").map_err(|err| SpatialError::InvalidCrop {
            reason: err.to_string(),
        })?;
        check(ImageFilterChain::default().with_crop(odd_size))?;
        let odd_pad = PadSpec::parse("10x8:1:0").map_err(|err| SpatialError::InvalidPad {
            reason: err.to_string(),
        })?;
        check(ImageFilterChain::default().with_pad(odd_pad))?;
        let odd_scale = ImageFilterChain::new(
            Some(ScaleSpec::Exact {
                width: nz(5),
                height: nz(2),
            }),
            ResizeAlgorithm::Bilinear,
        );
        check(odd_scale)?;
        Ok(())
    }

    #[test]
    fn failed_reservation_leaves_no_scratch_charge() {
        let mut budget = Budget::new(0, usize::MAX);
        let mut buffer: Vec<u8> = Vec::new();
        // Above isize::MAX, Vec's capacity arithmetic overflows and the
        // reservation fails even though the byte budget check passed.
        let huge = (usize::MAX >> 1).saturating_add(1);
        assert!(grow_budgeted(&mut buffer, huge, "huge", &mut budget, true).is_err());
        assert_eq!(
            budget.scratch, 0,
            "a failed reservation must not be charged to scratch"
        );
        assert!(
            buffer.is_empty(),
            "a failed reservation must not grow the vector"
        );
    }

    #[test]
    fn grow_budgeted_charges_only_retained_capacity() -> Result<(), SpatialError> {
        let mut buffer = Vec::with_capacity(64);
        buffer.resize(16, 0);
        let initial = buffer.capacity();
        let mut budget = Budget::new(0, 128);
        grow_budgeted(&mut buffer, 48, "reused", &mut budget, true)?;
        assert_eq!(
            budget.scratch,
            48_usize.saturating_sub(initial),
            "only the capacity the vector actually gained may be charged"
        );
        assert_eq!(buffer.len(), 48);
        Ok(())
    }

    #[test]
    fn packed_flip_without_pad_skips_pad_colour_conversion() -> Result<(), SpatialError> {
        let color = YuvColor::specified(YuvMatrix::Unsupported(8), YuvRange::Limited);
        let src = vec![7_u8; 4 * 4];
        let mut processor =
            SpatialProcessor::new(ImageFilterChain::default().with_flip(FlipAxis::Horizontal));
        let mut dst = Vec::new();
        let output = processor.filter_packed(
            &src,
            4,
            4,
            crate::scale::PackedPixelFormat::L8,
            &mut dst,
            1,
            color,
        )?;
        assert_eq!((output.width, output.height), (4, 4));
        assert_eq!(dst, src, "a flip needs no pad colour conversion");

        // A real pad still has to convert its colour and must reject the
        // unsupported matrix instead of guessing one.
        let pad = PadSpec::parse("6x6:1:1:black").map_err(|err| SpatialError::InvalidPad {
            reason: err.to_string(),
        })?;
        let mut padded = SpatialProcessor::new(
            ImageFilterChain::default()
                .with_flip(FlipAxis::Horizontal)
                .with_pad(pad),
        );
        let mut padded_dst = Vec::new();
        assert!(matches!(
            padded.filter_packed(
                &src,
                4,
                4,
                crate::scale::PackedPixelFormat::L8,
                &mut padded_dst,
                1,
                color,
            ),
            Err(SpatialError::InvalidPad { .. })
        ));
        Ok(())
    }

    #[test]
    fn packed_scale_charges_scaled_destination_under_one_cap() -> Result<(), SpatialError> {
        let chain = || {
            ImageFilterChain::new(
                Some(ScaleSpec::Exact {
                    width: nz(4),
                    height: nz(4),
                }),
                ResizeAlgorithm::Bilinear,
            )
            .with_flip(FlipAxis::Horizontal)
        };
        let src = vec![7_u8; 4 * 4 * 4];
        // Source + flip + scale canvases retain 192 bytes; growing the 64-byte
        // destination must be charged against the same 224-byte cap.
        let mut tight = SpatialProcessor::with_max_bytes(chain(), 224);
        let mut dst = Vec::new();
        assert!(matches!(
            tight.filter_packed(
                &src,
                4,
                4,
                crate::scale::PackedPixelFormat::Rgba8,
                &mut dst,
                1,
                YuvColor::default(),
            ),
            Err(SpatialError::MemoryCapExceeded { .. })
        ));

        // With a matching cap, a reused destination is already charged at
        // registration and needs no extra charge to fit.
        let mut roomy = SpatialProcessor::with_max_bytes(chain(), 256);
        let mut reused = vec![0_u8; 64];
        let output = roomy.filter_packed(
            &src,
            4,
            4,
            crate::scale::PackedPixelFormat::Rgba8,
            &mut reused,
            1,
            YuvColor::default(),
        )?;
        assert_eq!((output.width, output.height), (4, 4));
        Ok(())
    }

    #[test]
    fn planar_centered_pad_uses_chroma_alignment() -> Result<(), SpatialError> {
        let centered = || {
            PadSpec::parse("6x6").map_err(|err| SpatialError::InvalidPad {
                reason: err.to_string(),
            })
        };
        // With caller alignment 1 a 4x4 -> 6x6 centred pad used to resolve to
        // (1,1), which planar 4:2:0 rejects. Chroma alignment resolves it to
        // (0,0) instead.
        let (width, height, _, _) =
            run_nv12(ImageFilterChain::default().with_pad(centered()?), 4, 4)?;
        assert_eq!((width, height), (6, 6));

        let (src_y, src_u, src_v) = yuv420_sources(4, 4);
        let mut processor =
            SpatialProcessor::new(ImageFilterChain::default().with_pad(centered()?));
        let (mut dst_y, mut dst_u, mut dst_v) = (Vec::new(), Vec::new(), Vec::new());
        assert_eq!(
            processor.filter_yuv420(
                &src_y,
                &src_u,
                &src_v,
                4,
                4,
                &mut dst_y,
                &mut dst_u,
                &mut dst_v,
                1,
                YuvColor::default(),
            )?,
            (6, 6)
        );

        // Explicit odd offsets remain illegal: chroma cannot address them.
        let odd = PadSpec::parse("6x6:1:1").map_err(|err| SpatialError::InvalidPad {
            reason: err.to_string(),
        })?;
        let mut processor = SpatialProcessor::new(ImageFilterChain::default().with_pad(odd));
        let (nv_src_y, nv_src_uv) = nv12_source(4, 4);
        let (mut nv_dst_y, mut nv_dst_uv) = (Vec::new(), Vec::new());
        assert!(matches!(
            processor.filter_nv12(
                &nv_src_y,
                &nv_src_uv,
                4,
                4,
                4,
                4,
                &mut nv_dst_y,
                &mut nv_dst_uv,
                1,
                YuvColor::default(),
            ),
            Err(SpatialError::InvalidPad { .. })
        ));
        Ok(())
    }

    #[test]
    fn packed_l8_black_and_white_pad_use_full_range_endpoints() -> Result<(), SpatialError> {
        for (name, expected) in [("black", PACKED_BLACK), ("white", PACKED_WHITE)] {
            let spec = format!("6x6:1:1:{name}");
            let pad = PadSpec::parse(&spec).map_err(|err| SpatialError::InvalidPad {
                reason: err.to_string(),
            })?;
            let mut processor = SpatialProcessor::new(ImageFilterChain::default().with_pad(pad));
            let src = vec![90_u8; 4 * 4];
            let mut dst = Vec::new();
            processor.filter_packed(
                &src,
                4,
                4,
                crate::scale::PackedPixelFormat::L8,
                &mut dst,
                1,
                YuvColor::default(),
            )?;
            assert_eq!(dst[0], expected, "L8 {name} pad byte");
        }

        // La8 keeps the same full-range luminance in byte 0 and opaque alpha
        // in byte 1.
        let pad = PadSpec::parse("6x6:1:1:black").map_err(|err| SpatialError::InvalidPad {
            reason: err.to_string(),
        })?;
        let mut processor = SpatialProcessor::new(ImageFilterChain::default().with_pad(pad));
        let src = vec![90_u8; 4 * 4 * 2];
        let mut dst = Vec::new();
        let output = processor.filter_packed(
            &src,
            4,
            4,
            crate::scale::PackedPixelFormat::La8,
            &mut dst,
            1,
            YuvColor::default(),
        )?;
        assert_eq!((output.width, output.height), (6, 6));
        assert_eq!(&dst[..2], &[PACKED_BLACK, 255], "La8 pad bytes");
        Ok(())
    }
}
