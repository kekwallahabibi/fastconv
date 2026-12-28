//! Stateful VP9 decoder: frame headers, tile decoding, reference-frame
//! management, and the public push/pull surface.

use std::sync::Arc;

use crate::bits::{BitReader, BoolDecoder};
use crate::consts::{
    ALTREF_FRAME, B_HEIGHT_LOG2, B_WIDTH_LOG2, BLOCK_8X8, BLOCK_64X64, BLOCK_INVALID,
    BORDERINPIXELS, CAT_PROBS, COMPANDED_MVREF_THRESH, COMPOUND_REFERENCE, COUNTER_TO_CONTEXT,
    DC_PRED, DCT_VAL_CATEGORY6, EIGHTTAP, EIGHTTAP_SMOOTH, ENERGY_CLASS, EXTRA_BITS, GOLDEN_FRAME,
    IDX_N_COLUMN_TO_SUBBLOCK, INTER_MODE_TREE, INTERP_EXTEND, INTERP_FILTER_TREE, INTRA_FRAME,
    INTRA_MODE_TREE, LAST_FRAME, LITERAL_TO_TYPE, MAX_DIMENSION, MAX_PIXELS, MAX_SEGMENTS,
    MAX_TXSIZE_LOOKUP, MI_SIZE, MI_WIDTH_LOG2, MODE_2_COUNTER, MODE2TXFM_MAP, MV_BORDER,
    MV_CLASS_TREE, MV_FR_TREE, MV_JOINT_TREE, MV_REF_BLOCKS, NEARESTMV, NEARMV, NEWMV, NONE_FRAME,
    NUM_4X4_H, NUM_4X4_W, NUM_8X8_H, NUM_8X8_W, NUM_REF_FRAMES, PARTITION_HORZ, PARTITION_NONE,
    PARTITION_SPLIT, PARTITION_TREE, PARTITION_VERT, REFERENCE_MODE_SELECT, SEG_LVL_ALT_Q,
    SEG_LVL_MAX, SEG_LVL_REF_FRAME, SEG_LVL_SKIP, SEGMENT_FEATURE_BITS, SEGMENT_FEATURE_SIGNED,
    SEGMENT_TREE, SINGLE_REFERENCE, SIZE_GROUP, SUBSIZE_LOOKUP, SWITCHABLE, TOKEN_TREE, TX_4X4,
    TX_8X8, TX_16X16, TX_32X32, TX_ADST_DCT, TX_DCT_ADST, TX_DCT_DCT, TX_MODE_ALLOW_32X32,
    TX_MODE_ONLY_4X4, TX_MODE_SELECT, TX_MODE_TO_BIGGEST, TX_SIZE_8_TREE, TX_SIZE_16_TREE,
    TX_SIZE_32_TREE, ZERO_TOKEN, ZEROMV,
};
use crate::error::{Error, Result};
use crate::header::{FrameHeader, SegState};
use crate::loopfilter::{LevelLookup, LfModeInfo, loop_filter, plane_block_size, uv_tx_size};
use crate::predict::{FrameBuf, predict_inter_refs, predict_intra};
use crate::probs::{
    BLOCK_SIZE_GROUPS, CLASS0_SIZE, COMP_MODE_CONTEXTS, Counts, FRAME_CONTEXTS,
    INTER_MODE_CONTEXTS, INTERP_FILTER_CONTEXTS, IS_INTER_CONTEXTS, MV_CLASSES, MV_FR_SIZE,
    MV_OFFSET_BITS, PARTITION_CONTEXTS, ProbTables, REF_CONTEXTS, SKIP_CONTEXTS, TX_SIZE_CONTEXTS,
};
use crate::tables::INV_MAP_TABLE;
use crate::transform::inv_tx_2d;

pub(crate) const FRAME_MARKER: u32 = 2;
const SYNC_CODE: [u8; 3] = [0x49, 0x83, 0x42];

/// Persistent decoder state across frames.
// Decoder/tile state flags mirror the spec frame-header state bits.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug)]
pub(crate) struct DecoderState {
    pub(crate) probs: ProbTables,
    pub(crate) seg: SegState,
    pub(crate) counts: Counts,
    ref_slots: [Option<Arc<FrameBuf>>; NUM_REF_FRAMES],
    // Color/bit-depth state of the active sequence, set by key/intra-only
    // frames and inherited by inter frames (they signal no color_config).
    seq_bit_depth: u32,
    seq_color_space: u32,
    seq_color_range: u32,
    seq_subsampling_x: u32,
    seq_subsampling_y: u32,
    lf_ref_deltas: [i32; 4],
    lf_mode_deltas: [i32; 2],
    ref_sign_bias: [bool; 4],
    prev_segment_ids: Vec<u8>,
    cur_segment_ids: Vec<u8>,
    prev_mvs: Vec<[[i32; 2]; 2]>,
    prev_ref_frames: Vec<[u8; 2]>,
    have_prev_dims: bool,
    prev_width: u32,
    prev_height: u32,
    prev_show_frame_at_compute: bool,
    last_was_key: bool,
    started: bool,
}

impl Default for DecoderState {
    fn default() -> Self {
        Self::new()
    }
}

impl DecoderState {
    pub(crate) fn new() -> Self {
        Self {
            probs: ProbTables::new(),
            seg: SegState::default(),
            counts: Counts::default(),
            ref_slots: Default::default(),
            seq_bit_depth: 8,
            seq_color_space: 0,
            seq_color_range: 0,
            seq_subsampling_x: 1,
            seq_subsampling_y: 1,
            lf_ref_deltas: [1, 0, -1, -1],
            lf_mode_deltas: [0, 0],
            ref_sign_bias: [false; 4],
            prev_segment_ids: Vec::new(),
            cur_segment_ids: Vec::new(),
            prev_mvs: Vec::new(),
            prev_ref_frames: Vec::new(),
            have_prev_dims: false,
            prev_width: 0,
            prev_height: 0,
            prev_show_frame_at_compute: false,
            last_was_key: false,
            started: false,
        }
    }

    fn ref_dims(&self, idx: usize) -> (u32, u32) {
        self.ref_slots
            .get(idx)
            .and_then(|s| s.as_ref())
            .map_or((0, 0), |f| (f.width, f.height))
    }

    fn ref_frame(&self, slot: usize) -> Result<&FrameBuf> {
        self.ref_slots
            .get(slot)
            .and_then(|s| s.as_deref())
            .ok_or_else(|| Error::invalid("VP9 reference slot is not initialized"))
    }

    /// Dimension/pixel caps, enforced before any geometry-sized allocation
    /// (R-MEM-02/03): a header may signal up to 65536 per side, but segment
    /// maps are allocated from these values during header parse.
    fn validate_dimensions(width: u32, height: u32) -> Result<()> {
        if width == 0 || height == 0 || width > MAX_DIMENSION || height > MAX_DIMENSION {
            return Err(Error::invalid("VP9 frame dimensions are out of range"));
        }
        let pixels = u64::from(width).saturating_mul(u64::from(height));
        if pixels > MAX_PIXELS {
            return Err(Error::invalid(
                "VP9 frame pixel count exceeds the decoder cap",
            ));
        }
        Ok(())
    }

    fn alloc_zeroed_usize(n: usize) -> Result<Vec<u8>> {
        let mut v: Vec<u8> = Vec::new();
        v.try_reserve_exact(n)
            .map_err(|_| Error::invalid("VP9 segment map allocation failed"))?;
        v.resize(n, 0);
        Ok(v)
    }

    /// `compute_image_size` side effects (§7.2.6).
    fn compute_image_size(
        &mut self,
        hdr: &mut FrameHeader,
        show_frame: bool,
        error_resilient: bool,
    ) -> Result<()> {
        Self::validate_dimensions(hdr.width, hdr.height)?;
        let mi_cols = ((usize::try_from(hdr.width).unwrap_or(0)) + 7) >> 3;
        let mi_rows = ((usize::try_from(hdr.height).unwrap_or(0)) + 7) >> 3;
        hdr.mi_cols = mi_cols;
        hdr.mi_rows = mi_rows;
        hdr.sb64_cols = (mi_cols + 7) >> 3;
        hdr.sb64_rows = (mi_rows + 7) >> 3;
        let dims_changed =
            !self.have_prev_dims || self.prev_width != hdr.width || self.prev_height != hdr.height;
        if dims_changed {
            let n = mi_cols.saturating_mul(mi_rows);
            if self.cur_segment_ids.len() == n {
                self.cur_segment_ids.fill(0);
            } else {
                self.cur_segment_ids = Self::alloc_zeroed_usize(n)?;
            }
            if self.prev_segment_ids.len() != n {
                self.prev_segment_ids = Self::alloc_zeroed_usize(n)?;
            }
        }
        hdr.use_prev_frame_mvs = self.have_prev_dims
            && !dims_changed
            && self.prev_show_frame_at_compute
            && !error_resilient
            && !hdr.frame_is_intra;
        self.prev_width = hdr.width;
        self.prev_height = hdr.height;
        self.prev_show_frame_at_compute = show_frame;
        self.have_prev_dims = true;
        Ok(())
    }

    /// `setup_past_independence` (§7.2.7): invoked when `FrameIsIntra` or
    /// error-resilient.
    fn setup_past_independence(&mut self, mi_cols: usize, mi_rows: usize) -> Result<()> {
        self.seg.reset_past_independence();
        let n = mi_cols.saturating_mul(mi_rows);
        if self.prev_segment_ids.len() == n {
            self.prev_segment_ids.fill(0);
        } else {
            self.prev_segment_ids = Self::alloc_zeroed_usize(n)?;
        }
        self.lf_ref_deltas = [1, 0, -1, -1];
        self.lf_mode_deltas = [0, 0];
        self.ref_sign_bias = [false; 4];
        self.probs.reset_defaults();
        Ok(())
    }

    fn read_delta_q(rd: &mut BitReader<'_>) -> Result<i32> {
        if rd.read_bits(1)? == 1 {
            rd.read_signed(4)
        } else {
            Ok(0)
        }
    }

    fn read_prob(rd: &mut BitReader<'_>) -> Result<u8> {
        if rd.read_bits(1)? == 1 {
            let p = rd.read_bits(8)?;
            Ok(u8::try_from(p).unwrap_or(255))
        } else {
            Ok(255)
        }
    }

    fn persist_color_state(&mut self, hdr: &FrameHeader) {
        self.seq_bit_depth = hdr.bit_depth;
        self.seq_color_space = hdr.color_space;
        self.seq_color_range = hdr.color_range;
        self.seq_subsampling_x = hdr.subsampling_x;
        self.seq_subsampling_y = hdr.subsampling_y;
    }

    fn frame_size(
        &mut self,
        rd: &mut BitReader<'_>,
        hdr: &mut FrameHeader,
        show_frame: bool,
        error_resilient: bool,
    ) -> Result<()> {
        hdr.width = rd.read_bits(16)?.saturating_add(1);
        hdr.height = rd.read_bits(16)?.saturating_add(1);
        self.compute_image_size(hdr, show_frame, error_resilient)?;
        Ok(())
    }

    fn render_size(rd: &mut BitReader<'_>, hdr: &FrameHeader) -> Result<()> {
        let _ = hdr;
        if rd.read_bits(1)? == 1 {
            let _ = rd.read_bits(16)?;
            let _ = rd.read_bits(16)?;
        }
        Ok(())
    }

    fn color_config(rd: &mut BitReader<'_>, hdr: &mut FrameHeader) -> Result<()> {
        if hdr.profile >= 2 {
            hdr.bit_depth = if rd.read_bits(1)? == 1 { 12 } else { 10 };
        } else {
            hdr.bit_depth = 8;
        }
        hdr.color_space = rd.read_bits(3)?;
        if hdr.color_space == 7 && (hdr.profile == 0 || hdr.profile == 2) {
            // CS_RGB is only signalled by profiles 1/3, which are rejected
            // before color_config; a profile 0/2 stream claiming it is
            // malformed (VP9 §6.2.2).
            return Err(Error::invalid(
                "VP9 CS_RGB color space is invalid for profiles 0 and 2",
            ));
        }
        if hdr.color_space == 7 {
            // CS_RGB
            hdr.color_range = 1;
            if hdr.profile == 1 || hdr.profile == 3 {
                hdr.subsampling_x = 0;
                hdr.subsampling_y = 0;
                let _ = rd.read_bits(1)?;
            }
        } else {
            hdr.color_range = rd.read_bits(1)?;
            if hdr.profile == 1 || hdr.profile == 3 {
                hdr.subsampling_x = rd.read_bits(1)?;
                hdr.subsampling_y = rd.read_bits(1)?;
                let _ = rd.read_bits(1)?;
            } else {
                hdr.subsampling_x = 1;
                hdr.subsampling_y = 1;
            }
        }
        Ok(())
    }

    fn frame_sync(rd: &mut BitReader<'_>) -> Result<()> {
        for expected in SYNC_CODE {
            let b = rd.read_bits(8)?;
            if b != u32::from(expected) {
                return Err(Error::invalid("VP9 frame sync code mismatch"));
            }
        }
        Ok(())
    }

    /// Parse the uncompressed header (§6.2). Returns the header with
    /// `uncompressed_bytes` set after trailing-bit alignment by the caller.
    // Spec §6.2 header parsing mirrors the normative field order; index loops mirror transmitted-prefix lengths.
    #[allow(clippy::too_many_lines, clippy::needless_range_loop)]
    pub(crate) fn parse_uncompressed_header(&mut self, data: &[u8]) -> Result<FrameHeader> {
        let mut hdr = FrameHeader::default();
        let mut rd = BitReader::new(data);
        let marker = rd.read_bits(2)?;
        if marker != FRAME_MARKER {
            return Err(Error::invalid("VP9 frame marker is not 2"));
        }
        let profile_low = rd.read_bits(1)?;
        let profile_high = rd.read_bits(1)?;
        hdr.profile = (profile_high << 1) | profile_low;
        if hdr.profile == 3 {
            let _ = rd.read_bits(1)?;
        }
        // Profiles 1/3 allow 4:2:2/4:4:0/4:4:4/RGB chroma, which the pipeline
        // consumes as 4:2:0 only; reject explicitly rather than mis-decode.
        if hdr.profile == 1 || hdr.profile == 3 {
            return Err(Error::unsupported(
                "VP9 profiles 1 and 3 (4:2:2/4:4:4/RGB) are not supported",
            ));
        }
        hdr.show_existing = rd.read_bits(1)? == 1;
        if hdr.show_existing {
            hdr.frame_to_show = usize::try_from(rd.read_bits(3)?).unwrap_or(0);
            hdr.header_size = 0;
            hdr.refresh_flags = 0;
            hdr.lf_level = 0;
            rd.align_byte()?;
            hdr.uncompressed_bytes = rd.byte_pos();
            return Ok(hdr);
        }
        let frame_type = rd.read_bits(1)?; // 0 = key, 1 = inter
        hdr.is_key_frame = frame_type == 0;
        hdr.show_frame = rd.read_bits(1)? == 1;
        hdr.error_resilient = rd.read_bits(1)? == 1;
        if hdr.is_key_frame {
            Self::frame_sync(&mut rd)?;
            Self::color_config(&mut rd, &mut hdr)?;
            self.persist_color_state(&hdr);
            let (sf0, er0) = (hdr.show_frame, hdr.error_resilient);
            self.frame_size(&mut rd, &mut hdr, sf0, er0)?;
            Self::render_size(&mut rd, &hdr)?;
            hdr.refresh_flags = 0xFF;
            hdr.frame_is_intra = true;
            hdr.intra_only = false;
        } else {
            if hdr.show_frame {
                hdr.intra_only = false;
            } else {
                hdr.intra_only = rd.read_bits(1)? == 1;
            }
            hdr.frame_is_intra = hdr.intra_only;
            if hdr.error_resilient {
                hdr.reset_frame_context = 0;
            } else {
                hdr.reset_frame_context = rd.read_bits(2)?;
            }
            if hdr.intra_only {
                Self::frame_sync(&mut rd)?;
                if hdr.profile > 0 {
                    Self::color_config(&mut rd, &mut hdr)?;
                } else {
                    hdr.color_space = 0;
                    hdr.subsampling_x = 1;
                    hdr.subsampling_y = 1;
                    hdr.bit_depth = 8;
                }
                self.persist_color_state(&hdr);
                hdr.refresh_flags = rd.read_bits(8)?;
                let (sf0, er0) = (hdr.show_frame, hdr.error_resilient);
                self.frame_size(&mut rd, &mut hdr, sf0, er0)?;
                Self::render_size(&mut rd, &hdr)?;
            } else {
                // Inter frames signal no color_config: inherit the active
                // sequence's bit depth / color state (VP9 §6.2.2).
                hdr.bit_depth = self.seq_bit_depth;
                hdr.color_space = self.seq_color_space;
                hdr.color_range = self.seq_color_range;
                hdr.subsampling_x = self.seq_subsampling_x;
                hdr.subsampling_y = self.seq_subsampling_y;
                hdr.refresh_flags = rd.read_bits(8)?;
                for i in 0..3 {
                    hdr.ref_frame_idx[i] = usize::try_from(rd.read_bits(3)?).unwrap_or(0);
                    let bias = rd.read_bits(1)? == 1;
                    self.ref_sign_bias[usize::from(LAST_FRAME) + i] = bias;
                    hdr.ref_sign_bias[usize::from(LAST_FRAME) + i] = bias;
                }
                // frame_size_with_refs
                let mut found = false;
                for i in 0..3 {
                    let slot = hdr.ref_frame_idx[i];
                    if rd.read_bits(1)? == 1 {
                        let (w, h) = self.ref_dims(slot);
                        hdr.width = w;
                        hdr.height = h;
                        let (sf1, er1) = (hdr.show_frame, hdr.error_resilient);
                        self.compute_image_size(&mut hdr, sf1, er1)?;
                        found = true;
                        break;
                    }
                }
                if !found {
                    let (sf2, er2) = (hdr.show_frame, hdr.error_resilient);
                    self.frame_size(&mut rd, &mut hdr, sf2, er2)?;
                }
                Self::render_size(&mut rd, &hdr)?;
                hdr.allow_hp_mv = rd.read_bits(1)? == 1;
                // read_interpolation_filter
                if rd.read_bits(1)? == 1 {
                    hdr.interpolation_filter = SWITCHABLE;
                } else {
                    let raw = usize::try_from(rd.read_bits(2)?).unwrap_or(0);
                    hdr.interpolation_filter =
                        LITERAL_TO_TYPE.get(raw).copied().unwrap_or(EIGHTTAP_SMOOTH);
                }
            }
        }
        if hdr.error_resilient {
            hdr.refresh_frame_context = false;
            hdr.frame_parallel = true;
        } else {
            hdr.refresh_frame_context = rd.read_bits(1)? == 1;
            hdr.frame_parallel = rd.read_bits(1)? == 1;
        }
        hdr.frame_context_idx = usize::try_from(rd.read_bits(2)?).unwrap_or(0);

        if hdr.frame_is_intra || hdr.error_resilient {
            // setup_past_independence resets the persisted RefSignBias
            // (spec §7.2.7), but an error-resilient *inter* frame has just
            // signalled its own biases above; clobbering them would desync
            // the compressed header's compound-reference reads.
            let signalled_bias = hdr.ref_sign_bias;
            self.setup_past_independence(hdr.mi_cols, hdr.mi_rows)?;
            if hdr.frame_is_intra {
                hdr.ref_sign_bias = self.ref_sign_bias;
            } else {
                hdr.ref_sign_bias = signalled_bias;
                self.ref_sign_bias = signalled_bias;
            }
            if hdr.is_key_frame || hdr.error_resilient || hdr.reset_frame_context == 3 {
                for i in 0..FRAME_CONTEXTS {
                    self.probs.save_probs(i);
                }
            } else if hdr.reset_frame_context == 2 {
                self.probs.save_probs(hdr.frame_context_idx);
            }
            hdr.frame_context_idx = 0;
        }

        // loop_filter_params
        hdr.lf_level = i32::try_from(rd.read_bits(6)?).unwrap_or(0);
        hdr.lf_sharpness = i32::try_from(rd.read_bits(3)?).unwrap_or(0);
        hdr.lf_delta_enabled = rd.read_bits(1)? == 1;
        hdr.lf_delta_update = false;
        if hdr.lf_delta_enabled {
            hdr.lf_delta_update = rd.read_bits(1)? == 1;
            if hdr.lf_delta_update {
                for i in 0..4 {
                    if rd.read_bits(1)? == 1 {
                        let v = rd.read_signed(6)?;
                        self.lf_ref_deltas[i] = v;
                    }
                }
                for i in 0..2 {
                    if rd.read_bits(1)? == 1 {
                        let v = rd.read_signed(6)?;
                        self.lf_mode_deltas[i] = v;
                    }
                }
            }
        }

        // quantization_params
        hdr.base_q_idx = i32::try_from(rd.read_bits(8)?).unwrap_or(0);
        hdr.delta_q_y_dc = Self::read_delta_q(&mut rd)?;
        hdr.delta_q_uv_dc = Self::read_delta_q(&mut rd)?;
        hdr.delta_q_uv_ac = Self::read_delta_q(&mut rd)?;
        hdr.lossless = hdr.base_q_idx == 0
            && hdr.delta_q_y_dc == 0
            && hdr.delta_q_uv_dc == 0
            && hdr.delta_q_uv_ac == 0;

        // segmentation_params
        hdr.seg_enabled = rd.read_bits(1)? == 1;
        hdr.seg_update_map = false;
        hdr.seg_temporal_update = false;
        if hdr.seg_enabled {
            hdr.seg_update_map = rd.read_bits(1)? == 1;
            if hdr.seg_update_map {
                for i in 0..7 {
                    self.seg.tree_probs[i] = Self::read_prob(&mut rd)?;
                }
                hdr.seg_temporal_update = rd.read_bits(1)? == 1;
                for i in 0..3 {
                    self.seg.pred_prob[i] = if hdr.seg_temporal_update {
                        Self::read_prob(&mut rd)?
                    } else {
                        255
                    };
                }
            }
            let update_data = rd.read_bits(1)? == 1;
            if update_data {
                self.seg.abs_or_delta = rd.read_bits(1)? == 1;
                for i in 0..MAX_SEGMENTS {
                    for j in 0..SEG_LVL_MAX {
                        let enabled = rd.read_bits(1)? == 1;
                        self.seg.feature_enabled[i][j] = enabled;
                        let mut value: i32 = 0;
                        if enabled {
                            let bits = SEGMENT_FEATURE_BITS[j];
                            value = i32::try_from(rd.read_bits(bits)?).unwrap_or(0);
                            if SEGMENT_FEATURE_SIGNED[j] && rd.read_bits(1)? == 1 {
                                value = -value;
                            }
                        }
                        self.seg.feature_data[i][j] = value;
                    }
                }
            }
        }

        // tile_info
        let min_log2 = calc_min_log2_tile_cols(hdr.sb64_cols);
        let max_log2 = calc_max_log2_tile_cols(hdr.sb64_cols);
        let mut tile_cols_log2 = min_log2;
        while tile_cols_log2 < max_log2 {
            if rd.read_bits(1)? == 1 {
                tile_cols_log2 += 1;
            } else {
                break;
            }
        }
        hdr.tile_cols_log2 = tile_cols_log2;
        let mut rows_bit = rd.read_bits(1)?;
        if rows_bit == 1 {
            rows_bit += rd.read_bits(1)?;
        }
        hdr.tile_rows_log2 = rows_bit;

        hdr.header_size = usize::try_from(rd.read_bits(16)?).unwrap_or(0);
        rd.align_byte()?;
        hdr.uncompressed_bytes = rd.byte_pos();
        Ok(hdr)
    }

    fn setup_compound_reference_mode(hdr: &mut FrameHeader) {
        let bias = &hdr.ref_sign_bias;
        if bias[usize::from(LAST_FRAME)] == bias[usize::from(GOLDEN_FRAME)] {
            hdr.comp_fixed_ref = ALTREF_FRAME;
            hdr.comp_var_ref = [LAST_FRAME, GOLDEN_FRAME];
        } else if bias[usize::from(LAST_FRAME)] == bias[usize::from(ALTREF_FRAME)] {
            hdr.comp_fixed_ref = GOLDEN_FRAME;
            hdr.comp_var_ref = [LAST_FRAME, ALTREF_FRAME];
        } else {
            hdr.comp_fixed_ref = LAST_FRAME;
            hdr.comp_var_ref = [GOLDEN_FRAME, ALTREF_FRAME];
        }
    }
}

fn calc_min_log2_tile_cols(sb64_cols: usize) -> u32 {
    let mut min_log2 = 0_u32;
    while (64_usize << min_log2) < sb64_cols {
        min_log2 += 1;
    }
    min_log2
}

fn calc_max_log2_tile_cols(sb64_cols: usize) -> u32 {
    let mut max_log2 = 1_u32;
    while (sb64_cols >> max_log2) >= 4 {
        max_log2 += 1;
    }
    max_log2.saturating_sub(1)
}

fn inv_recenter_nonneg(v: i32, m: i32) -> i32 {
    if v > 2 * m {
        v
    } else if v & 1 == 1 {
        m - ((v + 1) >> 1)
    } else {
        m + (v >> 1)
    }
}

fn inv_remap_prob(delta_prob: u32, prob: u8) -> Result<u8> {
    let v = i32::from(
        *INV_MAP_TABLE
            .get(usize::try_from(delta_prob).unwrap_or(0))
            .ok_or_else(|| Error::invalid("VP9 prob delta out of range"))?,
    );
    // Spec §6.3.5: m = prob - 1 before recentering (the PDF's `m--` line).
    let m = i32::from(prob) - 1;
    let out = if (m << 1) <= 255 {
        1 + inv_recenter_nonneg(v, m)
    } else {
        255 - inv_recenter_nonneg(v, 255 - 1 - m)
    };
    Ok(u8::try_from(out.clamp(1, 255)).unwrap_or(255))
}

fn decode_term_subexp(dec: &mut BoolDecoder<'_>) -> u32 {
    if dec.read_literal(1) == 0 {
        return dec.read_literal(4);
    }
    if dec.read_literal(1) == 0 {
        return dec.read_literal(4).saturating_add(16);
    }
    if dec.read_literal(1) == 0 {
        return dec.read_literal(5).saturating_add(32);
    }
    let v = dec.read_literal(7);
    if v < 65 {
        v.saturating_add(64)
    } else {
        let bit = dec.read_literal(1);
        (v << 1).saturating_sub(1).saturating_add(bit)
    }
}

fn diff_update_prob(dec: &mut BoolDecoder<'_>, prob: u8) -> Result<u8> {
    if dec.read_bool(252) == 1 {
        let delta = decode_term_subexp(dec);
        inv_remap_prob(delta, prob)
    } else {
        Ok(prob)
    }
}

fn update_mv_prob(dec: &mut BoolDecoder<'_>, prob: u8) -> u8 {
    if dec.read_bool(252) == 1 {
        let mv_prob = dec.read_literal(7);
        u8::try_from(((mv_prob << 1) | 1).min(255)).unwrap_or(255)
    } else {
        prob
    }
}

impl DecoderState {
    /// Parse the compressed header (§6.3), applying diff updates to the
    /// active probability tables.
    // Spec §6.3.2 compressed-header layout is a long normative sequence; index loops mirror transmitted-prefix lengths.
    #[allow(clippy::too_many_lines, clippy::needless_range_loop)]
    pub(crate) fn parse_compressed_header(
        &mut self,
        hdr: &mut FrameHeader,
        dec: &mut BoolDecoder<'_>,
    ) -> Result<()> {
        // read_tx_mode
        if hdr.lossless {
            hdr.tx_mode = TX_MODE_ONLY_4X4;
        } else {
            let mut tx_mode = usize::try_from(dec.read_literal(2)).unwrap_or(0);
            if tx_mode == TX_MODE_ALLOW_32X32 {
                tx_mode += usize::try_from(dec.read_literal(1)).unwrap_or(0);
            }
            hdr.tx_mode = tx_mode;
        }
        if hdr.tx_mode == TX_MODE_SELECT {
            // Spec §6.3.2: three separate loops (8x8, then 16x16, then 32x32).
            for i in 0..TX_SIZE_CONTEXTS {
                for j in 0..(4 - 3) {
                    let cur = self.probs.tx_skip.tx[TX_8X8][i][j];
                    self.probs.tx_skip.tx[TX_8X8][i][j] = diff_update_prob(dec, cur)?;
                }
            }
            for i in 0..TX_SIZE_CONTEXTS {
                for j in 0..(4 - 2) {
                    let cur = self.probs.tx_skip.tx[TX_16X16][i][j];
                    self.probs.tx_skip.tx[TX_16X16][i][j] = diff_update_prob(dec, cur)?;
                }
            }
            for i in 0..TX_SIZE_CONTEXTS {
                for j in 0..(4 - 1) {
                    let cur = self.probs.tx_skip.tx[TX_32X32][i][j];
                    self.probs.tx_skip.tx[TX_32X32][i][j] = diff_update_prob(dec, cur)?;
                }
            }
        }
        // read_coef_probs
        let max_tx = TX_MODE_TO_BIGGEST[hdr.tx_mode];
        for tx_sz in 0..=max_tx {
            if dec.read_literal(1) == 1 {
                for i in 0..2 {
                    for j in 0..2 {
                        for k in 0..6 {
                            let max_l = if k == 0 { 3 } else { 6 };
                            for l in 0..max_l {
                                for m in 0..3 {
                                    let cur = self.probs.main.coef[tx_sz][i][j][k][l][m];
                                    self.probs.main.coef[tx_sz][i][j][k][l][m] =
                                        diff_update_prob(dec, cur)?;
                                }
                            }
                        }
                    }
                }
            }
        }
        // read_skip_prob
        for i in 0..SKIP_CONTEXTS {
            let cur = self.probs.tx_skip.skip[i];
            self.probs.tx_skip.skip[i] = diff_update_prob(dec, cur)?;
        }
        if hdr.frame_is_intra {
            return Ok(());
        }
        // read_inter_mode_probs
        for i in 0..INTER_MODE_CONTEXTS {
            for j in 0..3 {
                let cur = self.probs.main.inter_mode[i][j];
                self.probs.main.inter_mode[i][j] = diff_update_prob(dec, cur)?;
            }
        }
        if hdr.interpolation_filter == SWITCHABLE {
            for j in 0..INTERP_FILTER_CONTEXTS {
                for i in 0..2 {
                    let cur = self.probs.main.interp_filter[j][i];
                    self.probs.main.interp_filter[j][i] = diff_update_prob(dec, cur)?;
                }
            }
        }
        for i in 0..IS_INTER_CONTEXTS {
            let cur = self.probs.main.is_inter[i];
            self.probs.main.is_inter[i] = diff_update_prob(dec, cur)?;
        }
        // frame_reference_mode
        let mut compound_allowed = false;
        for i in 1..3 {
            if hdr.ref_sign_bias[i + 1] != hdr.ref_sign_bias[1] {
                compound_allowed = true;
            }
        }
        if compound_allowed {
            let first = dec.read_literal(1);
            if first == 0 {
                hdr.reference_mode = SINGLE_REFERENCE;
            } else if dec.read_literal(1) == 0 {
                hdr.reference_mode = COMPOUND_REFERENCE;
                Self::setup_compound_reference_mode(hdr);
            } else {
                hdr.reference_mode = REFERENCE_MODE_SELECT;
                Self::setup_compound_reference_mode(hdr);
            }
        } else {
            hdr.reference_mode = SINGLE_REFERENCE;
        }
        // frame_reference_mode_probs
        if hdr.reference_mode == REFERENCE_MODE_SELECT {
            for i in 0..COMP_MODE_CONTEXTS {
                let cur = self.probs.main.comp_mode[i];
                self.probs.main.comp_mode[i] = diff_update_prob(dec, cur)?;
            }
        }
        if hdr.reference_mode != COMPOUND_REFERENCE {
            for i in 0..REF_CONTEXTS {
                let c0 = self.probs.main.single_ref[i][0];
                self.probs.main.single_ref[i][0] = diff_update_prob(dec, c0)?;
                let c1 = self.probs.main.single_ref[i][1];
                self.probs.main.single_ref[i][1] = diff_update_prob(dec, c1)?;
            }
        }
        if hdr.reference_mode != SINGLE_REFERENCE {
            for i in 0..REF_CONTEXTS {
                let cur = self.probs.main.comp_ref[i];
                self.probs.main.comp_ref[i] = diff_update_prob(dec, cur)?;
            }
        }
        // read_y_mode_probs
        for i in 0..BLOCK_SIZE_GROUPS {
            for j in 0..9 {
                let cur = self.probs.main.y_mode[i][j];
                self.probs.main.y_mode[i][j] = diff_update_prob(dec, cur)?;
            }
        }
        // read_partition_probs
        for i in 0..PARTITION_CONTEXTS {
            for j in 0..3 {
                let cur = self.probs.main.partition[i][j];
                self.probs.main.partition[i][j] = diff_update_prob(dec, cur)?;
            }
        }
        // mv_probs
        for j in 0..3 {
            let cur = self.probs.main.mv_joint[j];
            self.probs.main.mv_joint[j] = update_mv_prob(dec, cur);
        }
        for i in 0..2 {
            let cur = self.probs.main.mv_sign[i];
            self.probs.main.mv_sign[i] = update_mv_prob(dec, cur);
            for j in 0..(MV_CLASSES - 1) {
                let cur = self.probs.main.mv_class[i][j];
                self.probs.main.mv_class[i][j] = update_mv_prob(dec, cur);
            }
            let cur = self.probs.main.mv_class0_bit[i];
            self.probs.main.mv_class0_bit[i] = update_mv_prob(dec, cur);
            for j in 0..MV_OFFSET_BITS {
                let cur = self.probs.main.mv_bits[i][j];
                self.probs.main.mv_bits[i][j] = update_mv_prob(dec, cur);
            }
        }
        for i in 0..2 {
            for j in 0..CLASS0_SIZE {
                for k in 0..(MV_FR_SIZE - 1) {
                    let cur = self.probs.main.mv_class0_fr[i][j][k];
                    self.probs.main.mv_class0_fr[i][j][k] = update_mv_prob(dec, cur);
                }
            }
            for k in 0..(MV_FR_SIZE - 1) {
                let cur = self.probs.main.mv_fr[i][k];
                self.probs.main.mv_fr[i][k] = update_mv_prob(dec, cur);
            }
        }
        if hdr.allow_hp_mv {
            for i in 0..2 {
                let c0 = self.probs.main.mv_class0_hp[i];
                self.probs.main.mv_class0_hp[i] = update_mv_prob(dec, c0);
                let c1 = self.probs.main.mv_hp[i];
                self.probs.main.mv_hp[i] = update_mv_prob(dec, c1);
            }
        }
        Ok(())
    }
}

/// Per-8x8 mode-info grid for the frame under decode.
#[derive(Debug, Clone)]
struct ModeGrid {
    y_modes: Vec<u16>,
    sub_modes: Vec<[u8; 4]>,
    skips: Vec<u8>,
    tx_sizes: Vec<u8>,
    segment_ids: Vec<u8>,
    ref_frames: Vec<[u8; 2]>,
    interp_filters: Vec<u8>,
    mvs: Vec<[[i32; 2]; 2]>,
    sub_mvs: Vec<[[[i32; 2]; 4]; 2]>,
    mi_sizes: Vec<u8>,
}

impl ModeGrid {
    fn fallible<T: Clone>(n: usize, fill: T) -> Result<Vec<T>> {
        let mut v: Vec<T> = Vec::new();
        v.try_reserve_exact(n)
            .map_err(|_| Error::invalid("VP9 mode grid allocation failed"))?;
        v.resize(n, fill);
        Ok(v)
    }

    fn new(n: usize) -> Result<Self> {
        Ok(Self {
            y_modes: Self::fallible(n, u16::try_from(DC_PRED).unwrap_or(0))?,
            sub_modes: Self::fallible(n, [u8::try_from(DC_PRED).unwrap_or(0); 4])?,
            skips: Self::fallible(n, 0_u8)?,
            tx_sizes: Self::fallible(n, 0_u8)?,
            segment_ids: Self::fallible(n, 0_u8)?,
            ref_frames: Self::fallible(n, [INTRA_FRAME, NONE_FRAME])?,
            interp_filters: Self::fallible(n, 0_u8)?,
            mvs: Self::fallible(n, [[0_i32, 0]; 2])?,
            sub_mvs: Self::fallible(n, [[[0_i32, 0]; 4]; 2])?,
            mi_sizes: Self::fallible(n, u8::try_from(BLOCK_8X8).unwrap_or(0))?,
        })
    }
}

/// Working context for tile decoding of one frame.
#[allow(clippy::struct_excessive_bools)]
struct TileCtx<'a> {
    probs: ProbTables,
    counts: Counts,
    seg: SegState,
    ref_slots: &'a [Option<Arc<FrameBuf>>; NUM_REF_FRAMES],
    prev_mvs: &'a [[[i32; 2]; 2]],
    prev_ref_frames: &'a [[u8; 2]],
    prev_segment_ids: Vec<u8>,
    cur_segment_ids: Vec<u8>,
    hdr: FrameHeader,
    frame: FrameBuf,
    dec: BoolDecoder<'a>,
    grid: ModeGrid,
    above_nonzero: Vec<Vec<u8>>,
    left_nonzero: Vec<Vec<u8>>,
    above_partition: Vec<u8>,
    left_partition: Vec<u8>,
    above_seg_pred: Vec<u8>,
    left_seg_pred: Vec<u8>,
    mi_col_start: usize,
    mi_col_end: usize,
    mi_row_start: usize,
    mi_row_end: usize,
    // Current block state.
    mi_row: usize,
    mi_col: usize,
    mi_size: usize,
    avail_u: bool,
    avail_l: bool,
    segment_id: usize,
    skip: bool,
    tx_size: usize,
    is_inter: bool,
    y_mode: usize,
    uv_mode: usize,
    sub_modes: [usize; 4],
    ref_frame: [u8; 2],
    interp_filter: usize,
    block_mvs: [[[i32; 2]; 4]; 2],
    best_mvs: [[i32; 2]; 2],
    nearest_mvs: [[i32; 2]; 2],
    near_mvs: [[i32; 2]; 2],
    ref_list_mvs: [[i32; 2]; 2],
    candidate_mvs: [[i32; 2]; 2],
    candidate_frames: [u8; 2],
    mode_context: [usize; 4],
    left_ref_frame: [u8; 2],
    above_ref_frame: [u8; 2],
    tokens: [i32; 1024],
    token_cache: [usize; 1024],
    cur_tx_type: usize,
    eob_total: u32,
}

fn read_tree_with(
    dec: &mut BoolDecoder<'_>,
    tree: &[i32],
    get_prob: &dyn Fn(usize) -> u8,
) -> Result<i32> {
    let mut n: i32 = 0;
    loop {
        let node = usize::try_from(n >> 1).unwrap_or(0);
        let bit = dec.read_bool(u32::from(get_prob(node)));
        let idx = usize::try_from(n + i32::try_from(bit).unwrap_or(0))
            .map_err(|_| Error::invalid("VP9 tree overrun"))?;
        n = *tree
            .get(idx)
            .ok_or_else(|| Error::invalid("VP9 tree index out of range"))?;
        if n <= 0 {
            return Ok(-n);
        }
    }
}

impl TileCtx<'_> {
    fn tree(&mut self, tree: &[i32], get_prob: &dyn Fn(usize) -> u8) -> Result<i32> {
        read_tree_with(&mut self.dec, tree, get_prob)
    }

    fn binary(&mut self, prob: u8) -> u32 {
        self.dec.read_bool(u32::from(prob))
    }

    fn grid_idx(&self, r: usize, c: usize) -> usize {
        r.saturating_mul(self.hdr.mi_cols).saturating_add(c)
    }

    fn seg_active(&self, level: usize) -> bool {
        self.seg
            .feature_active(self.hdr.seg_enabled, self.segment_id, level)
    }

    fn clear_left_context(&mut self) {
        for row in &mut self.left_nonzero {
            row.fill(0);
        }
        self.left_partition.fill(0);
        self.left_seg_pred.fill(0);
    }

    fn clear_above_context(&mut self) {
        for row in &mut self.above_nonzero {
            row.fill(0);
        }
        self.above_partition.fill(0);
        self.above_seg_pred.fill(0);
    }

    fn read_tx_size(&mut self, allow_select: bool) -> Result<()> {
        let max_tx = MAX_TXSIZE_LOOKUP[self.mi_size];
        if allow_select && self.hdr.tx_mode == TX_MODE_SELECT && self.mi_size >= BLOCK_8X8 {
            let mut above = max_tx;
            if self.avail_u
                && self.grid.skips[self.grid_idx(self.mi_row.saturating_sub(1), self.mi_col)] == 0
            {
                above = self.grid.tx_sizes
                    [self.grid_idx(self.mi_row.saturating_sub(1), self.mi_col)]
                    as usize;
            }
            let mut left = max_tx;
            if self.avail_l
                && self.grid.skips[self.grid_idx(self.mi_row, self.mi_col.saturating_sub(1))] == 0
            {
                left = self.grid.tx_sizes[self.grid_idx(self.mi_row, self.mi_col.saturating_sub(1))]
                    as usize;
            }
            if !self.avail_l {
                left = above;
            }
            if !self.avail_u {
                above = left;
            }
            let ctx = usize::from(above + left > max_tx);
            let tree: &[i32] = match max_tx {
                TX_32X32 => &TX_SIZE_32_TREE,
                TX_16X16 => &TX_SIZE_16_TREE,
                _ => &TX_SIZE_8_TREE,
            };
            let probs = self.probs.tx_skip.tx[max_tx][ctx];
            let v = self.tree(tree, &|node| probs.get(node).copied().unwrap_or(128))?;
            self.tx_size = usize::try_from(v).unwrap_or(0);
            if let Some(slot) = self
                .counts
                .tx_size
                .get_mut(max_tx)
                .and_then(|a| a.get_mut(ctx))
                .and_then(|a| a.get_mut(self.tx_size))
            {
                *slot += 1;
            }
        } else {
            self.tx_size = max_tx.min(TX_MODE_TO_BIGGEST[self.hdr.tx_mode]);
        }
        Ok(())
    }

    fn read_skip(&mut self) {
        if self.seg_active(SEG_LVL_SKIP) {
            self.skip = true;
            return;
        }
        let mut ctx = 0_usize;
        if self.avail_u {
            ctx += usize::from(
                self.grid.skips[self.grid_idx(self.mi_row.saturating_sub(1), self.mi_col)],
            );
        }
        if self.avail_l {
            ctx += usize::from(
                self.grid.skips[self.grid_idx(self.mi_row, self.mi_col.saturating_sub(1))],
            );
        }
        let prob = self.probs.tx_skip.skip[ctx];
        self.skip = self.binary(prob) == 1;
        if let Some(slot) = self
            .counts
            .skip
            .get_mut(ctx)
            .and_then(|a| a.get_mut(usize::from(self.skip)))
        {
            *slot += 1;
        }
    }

    fn intra_segment_id(&mut self) -> Result<()> {
        if self.hdr.seg_enabled && self.hdr.seg_update_map {
            let probs = self.seg.tree_probs;
            let v = self.tree(&SEGMENT_TREE, &|node| {
                probs.get(node).copied().unwrap_or(128)
            })?;
            self.segment_id = usize::try_from(v).unwrap_or(0);
        } else {
            self.segment_id = 0;
        }
        Ok(())
    }

    fn get_predicted_segment_id(&self) -> usize {
        let bw = NUM_8X8_W[self.mi_size];
        let bh = NUM_8X8_H[self.mi_size];
        let xmis = bw.min(self.hdr.mi_cols.saturating_sub(self.mi_col));
        let ymis = bh.min(self.hdr.mi_rows.saturating_sub(self.mi_row));
        let mut seg = 7_usize;
        for y in 0..ymis {
            for x in 0..xmis {
                let idx = self.grid_idx(self.mi_row + y, self.mi_col + x);
                if let Some(v) = self.prev_segment_ids.get(idx) {
                    seg = seg.min(usize::from(*v));
                }
            }
        }
        seg
    }

    fn inter_segment_id(&mut self) -> Result<()> {
        if !self.hdr.seg_enabled {
            self.segment_id = 0;
            return Ok(());
        }
        let predicted = self.get_predicted_segment_id();
        if self.hdr.seg_update_map {
            if self.hdr.seg_temporal_update {
                let ctx = (self.left_seg_pred.get(self.mi_row).copied().unwrap_or(0)
                    + self.above_seg_pred.get(self.mi_col).copied().unwrap_or(0))
                    as usize;
                let prob = self.seg.pred_prob.get(ctx).copied().unwrap_or(255);
                let seg_pred = self.binary(prob) == 1;
                if seg_pred {
                    self.segment_id = predicted;
                } else {
                    let probs = self.seg.tree_probs;
                    let v = self.tree(&SEGMENT_TREE, &|node| {
                        probs.get(node).copied().unwrap_or(128)
                    })?;
                    self.segment_id = usize::try_from(v).unwrap_or(0);
                }
                let bw = NUM_8X8_W[self.mi_size];
                let bh = NUM_8X8_H[self.mi_size];
                for i in 0..bw {
                    if let Some(slot) = self.above_seg_pred.get_mut(self.mi_col + i) {
                        *slot = u8::from(seg_pred);
                    }
                }
                for i in 0..bh {
                    if let Some(slot) = self.left_seg_pred.get_mut(self.mi_row + i) {
                        *slot = u8::from(seg_pred);
                    }
                }
            } else {
                let probs = self.seg.tree_probs;
                let v = self.tree(&SEGMENT_TREE, &|node| {
                    probs.get(node).copied().unwrap_or(128)
                })?;
                self.segment_id = usize::try_from(v).unwrap_or(0);
            }
        } else {
            self.segment_id = predicted;
        }
        Ok(())
    }

    fn kf_neighbor_modes(&self, major8: bool, idx: usize, idy: usize) -> (usize, usize) {
        if major8 {
            let above = if self.avail_u {
                self.grid.sub_modes[self.grid_idx(self.mi_row.saturating_sub(1), self.mi_col)][2]
                    as usize
            } else {
                DC_PRED
            };
            let left = if self.avail_l {
                self.grid.sub_modes[self.grid_idx(self.mi_row, self.mi_col.saturating_sub(1))][1]
                    as usize
            } else {
                DC_PRED
            };
            (above, left)
        } else {
            let above = if idy != 0 {
                self.sub_modes[idx]
            } else if self.avail_u {
                self.grid.sub_modes[self.grid_idx(self.mi_row.saturating_sub(1), self.mi_col)]
                    [2 + idx] as usize
            } else {
                DC_PRED
            };
            let left = if idx != 0 {
                self.sub_modes[idy * 2]
            } else if self.avail_l {
                self.grid.sub_modes[self.grid_idx(self.mi_row, self.mi_col.saturating_sub(1))]
                    [1 + idy * 2] as usize
            } else {
                DC_PRED
            };
            (above, left)
        }
    }

    fn read_default_intra_mode(&mut self, abovemode: usize, leftmode: usize) -> Result<usize> {
        let probs = self.probs.main.kf_y_mode[abovemode][leftmode];
        let v = self.tree(&INTRA_MODE_TREE, &|node| {
            probs.get(node).copied().unwrap_or(128)
        })?;
        Ok(usize::try_from(v).unwrap_or(0))
    }

    fn read_uv_mode_kf(&mut self) -> Result<()> {
        let probs = self.probs.main.kf_uv_mode[self.y_mode];
        let v = self.tree(&INTRA_MODE_TREE, &|node| {
            probs.get(node).copied().unwrap_or(128)
        })?;
        self.uv_mode = usize::try_from(v).unwrap_or(0);
        Ok(())
    }

    fn intra_frame_mode_info(&mut self) -> Result<()> {
        self.intra_segment_id()?;
        self.read_skip();
        self.read_tx_size(true)?;
        self.ref_frame = [INTRA_FRAME, NONE_FRAME];
        self.is_inter = false;
        if self.mi_size >= BLOCK_8X8 {
            let (above, left) = self.kf_neighbor_modes(true, 0, 0);
            let mode = self.read_default_intra_mode(above, left)?;
            self.y_mode = mode;
            self.sub_modes = [mode; 4];
        } else {
            let num4_width = NUM_4X4_W[self.mi_size];
            let num4_height = NUM_4X4_H[self.mi_size];
            let mut idy = 0_usize;
            while idy < 2 {
                let mut idx = 0_usize;
                while idx < 2 {
                    let (above, left) = self.kf_neighbor_modes(false, idx, idy);
                    let mode = self.read_default_intra_mode(above, left)?;
                    for y2 in 0..num4_height {
                        for x2 in 0..num4_width {
                            self.sub_modes[(idy + y2) * 2 + idx + x2] = mode;
                        }
                    }
                    self.y_mode = mode;
                    idx += num4_width;
                }
                idy += num4_height;
            }
        }
        self.read_uv_mode_kf()
    }

    fn is_inter_context(&self, left_intra: bool, above_intra: bool) -> usize {
        if self.avail_u && self.avail_l {
            if left_intra && above_intra {
                3
            } else {
                usize::from(left_intra || above_intra)
            }
        } else if self.avail_u || self.avail_l {
            2 * usize::from(if self.avail_u {
                above_intra
            } else {
                left_intra
            })
        } else {
            0
        }
    }

    fn read_is_inter(&mut self, left_intra: bool, above_intra: bool) {
        if self.seg_active(SEG_LVL_REF_FRAME) {
            let value = self.seg.feature_data[self.segment_id][SEG_LVL_REF_FRAME];
            self.is_inter = value != i32::from(INTRA_FRAME);
            return;
        }
        let ctx = self.is_inter_context(left_intra, above_intra);
        let prob = self.probs.main.is_inter[ctx];
        self.is_inter = self.binary(prob) == 1;
        if let Some(slot) = self
            .counts
            .is_inter
            .get_mut(ctx)
            .and_then(|a| a.get_mut(usize::from(self.is_inter)))
        {
            *slot += 1;
        }
    }

    fn intra_block_mode_info(&mut self) -> Result<()> {
        self.ref_frame = [INTRA_FRAME, NONE_FRAME];
        if self.mi_size >= BLOCK_8X8 {
            let ctx = SIZE_GROUP[self.mi_size];
            let probs = self.probs.main.y_mode[ctx];
            let v = self.tree(&INTRA_MODE_TREE, &|node| {
                probs.get(node).copied().unwrap_or(128)
            })?;
            self.y_mode = usize::try_from(v).unwrap_or(0);
            self.sub_modes = [self.y_mode; 4];
            if let Some(slot) = self
                .counts
                .intra_mode
                .get_mut(ctx)
                .and_then(|a| a.get_mut(self.y_mode))
            {
                *slot += 1;
            }
        } else {
            let num4_width = NUM_4X4_W[self.mi_size];
            let num4_height = NUM_4X4_H[self.mi_size];
            let probs = self.probs.main.y_mode[0];
            let mut idy = 0_usize;
            while idy < 2 {
                let mut idx = 0_usize;
                while idx < 2 {
                    let v = usize::try_from(self.tree(&INTRA_MODE_TREE, &|node| {
                        probs.get(node).copied().unwrap_or(128)
                    })?)
                    .unwrap_or(0);
                    for y2 in 0..num4_height {
                        for x2 in 0..num4_width {
                            self.sub_modes[(idy + y2) * 2 + idx + x2] = v;
                        }
                    }
                    self.y_mode = v;
                    if let Some(slot) = self.counts.intra_mode[0].get_mut(v) {
                        *slot += 1;
                    }
                    idx += num4_width;
                }
                idy += num4_height;
            }
        }
        let probs = self.probs.main.uv_mode[self.y_mode];
        let v = usize::try_from(self.tree(&INTRA_MODE_TREE, &|node| {
            probs.get(node).copied().unwrap_or(128)
        })?)
        .unwrap_or(0);
        self.uv_mode = v;
        if let Some(slot) = self
            .counts
            .uv_mode
            .get_mut(self.y_mode)
            .and_then(|a| a.get_mut(v))
        {
            *slot += 1;
        }
        Ok(())
    }

    // The four neighbour-intra flags mirror the spec §8.5.2 context derivation inputs.
    #[allow(clippy::fn_params_excessive_bools)]
    fn comp_mode_context(
        &self,
        left_intra: bool,
        above_intra: bool,
        left_single: bool,
        above_single: bool,
    ) -> usize {
        let fixed = self.hdr.comp_fixed_ref;
        if self.avail_u && self.avail_l {
            if above_single && left_single {
                usize::from((self.above_ref_frame[0] == fixed) ^ (self.left_ref_frame[0] == fixed))
            } else if above_single {
                2 + usize::from(self.above_ref_frame[0] == fixed || above_intra)
            } else if left_single {
                2 + usize::from(self.left_ref_frame[0] == fixed || left_intra)
            } else {
                4
            }
        } else if self.avail_u {
            if above_single {
                usize::from(self.above_ref_frame[0] == fixed)
            } else {
                3
            }
        } else if self.avail_l {
            if left_single {
                usize::from(self.left_ref_frame[0] == fixed)
            } else {
                3
            }
        } else {
            1
        }
    }

    // The four neighbour-intra flags mirror the spec §8.5.2 context derivation inputs.
    #[allow(clippy::fn_params_excessive_bools)]
    fn comp_ref_context(
        &self,
        left_intra: bool,
        above_intra: bool,
        left_single: bool,
        above_single: bool,
    ) -> usize {
        let var_ref = self.hdr.comp_var_ref;
        let var_idx = usize::from(self.hdr.ref_sign_bias[usize::from(self.hdr.comp_fixed_ref)]);
        if self.avail_u && self.avail_l {
            if above_intra && left_intra {
                return 2;
            }
            if left_intra {
                return if above_single {
                    1 + 2 * usize::from(self.above_ref_frame[0] != var_ref[1])
                } else {
                    1 + 2 * usize::from(self.above_ref_frame[var_idx] != var_ref[1])
                };
            }
            if above_intra {
                return if left_single {
                    1 + 2 * usize::from(self.left_ref_frame[0] != var_ref[1])
                } else {
                    1 + 2 * usize::from(self.left_ref_frame[var_idx] != var_ref[1])
                };
            }
            let ref_above = if above_single {
                self.above_ref_frame[0]
            } else {
                self.above_ref_frame[var_idx]
            };
            let ref_left = if left_single {
                self.left_ref_frame[0]
            } else {
                self.left_ref_frame[var_idx]
            };
            if ref_above == ref_left && var_ref[1] == ref_above {
                return 0;
            }
            if left_single && above_single {
                if (ref_above == self.hdr.comp_fixed_ref && ref_left == var_ref[0])
                    || (ref_left == self.hdr.comp_fixed_ref && ref_above == var_ref[0])
                {
                    return 4;
                }
                if ref_above == ref_left {
                    return 3;
                }
                return 1;
            }
            if left_single || above_single {
                let ref_compound = if left_single { ref_above } else { ref_left };
                let ref_single = if above_single { ref_above } else { ref_left };
                if ref_compound == var_ref[1] && ref_single != var_ref[1] {
                    return 1;
                }
                if ref_single == var_ref[1] && ref_compound != var_ref[1] {
                    return 2;
                }
                return 4;
            }
            if ref_above == ref_left { 4 } else { 2 }
        } else if self.avail_u {
            if above_intra {
                2
            } else if above_single {
                3 * usize::from(self.above_ref_frame[0] != var_ref[1])
            } else {
                4 * usize::from(self.above_ref_frame[var_idx] != var_ref[1])
            }
        } else if self.avail_l {
            if left_intra {
                2
            } else if left_single {
                3 * usize::from(self.left_ref_frame[0] != var_ref[1])
            } else {
                4 * usize::from(self.left_ref_frame[var_idx] != var_ref[1])
            }
        } else {
            2
        }
    }

    // The four neighbour-intra flags mirror the spec §8.5.2 context derivation inputs.
    #[allow(clippy::fn_params_excessive_bools)]
    fn single_ref_p1_context(
        &self,
        left_intra: bool,
        above_intra: bool,
        left_single: bool,
        above_single: bool,
    ) -> usize {
        let is_last = |v: u8| usize::from(v == LAST_FRAME);
        if self.avail_u && self.avail_l {
            if above_intra && left_intra {
                return 2;
            }
            if left_intra {
                return if above_single {
                    4 * is_last(self.above_ref_frame[0])
                } else {
                    1 + (is_last(self.above_ref_frame[0]) | is_last(self.above_ref_frame[1]))
                };
            }
            if above_intra {
                return if left_single {
                    4 * is_last(self.left_ref_frame[0])
                } else {
                    1 + (is_last(self.left_ref_frame[0]) | is_last(self.left_ref_frame[1]))
                };
            }
            if above_single && left_single {
                return 2 * is_last(self.above_ref_frame[0]) + 2 * is_last(self.left_ref_frame[0]);
            }
            if !above_single && !left_single {
                return 1
                    + (is_last(self.above_ref_frame[0])
                        | is_last(self.above_ref_frame[1])
                        | is_last(self.left_ref_frame[0])
                        | is_last(self.left_ref_frame[1]));
            }
            let ref_single = if above_single {
                self.above_ref_frame[0]
            } else {
                self.left_ref_frame[0]
            };
            let crf1 = if above_single {
                self.left_ref_frame[0]
            } else {
                self.above_ref_frame[0]
            };
            let crf2 = if above_single {
                self.left_ref_frame[1]
            } else {
                self.above_ref_frame[1]
            };
            if ref_single == LAST_FRAME {
                3 + (is_last(crf1) | is_last(crf2))
            } else {
                is_last(crf1) | is_last(crf2)
            }
        } else if self.avail_u {
            if above_intra {
                2
            } else if above_single {
                4 * is_last(self.above_ref_frame[0])
            } else {
                1 + (is_last(self.above_ref_frame[0]) | is_last(self.above_ref_frame[1]))
            }
        } else if self.avail_l {
            if left_intra {
                2
            } else if left_single {
                4 * is_last(self.left_ref_frame[0])
            } else {
                1 + (is_last(self.left_ref_frame[0]) | is_last(self.left_ref_frame[1]))
            }
        } else {
            2
        }
    }

    // The four neighbour-intra flags mirror the spec §8.5.2 context derivation inputs.
    #[allow(clippy::fn_params_excessive_bools)]
    fn single_ref_p2_context(
        &self,
        left_intra: bool,
        above_intra: bool,
        left_single: bool,
        above_single: bool,
    ) -> usize {
        let is_golden = |v: u8| usize::from(v == GOLDEN_FRAME);
        if self.avail_u && self.avail_l {
            if above_intra && left_intra {
                return 2;
            }
            if left_intra {
                if above_single {
                    if self.above_ref_frame[0] == LAST_FRAME {
                        return 3;
                    }
                    return 4 * is_golden(self.above_ref_frame[0]);
                }
                return 1 + 2
                    * (is_golden(self.above_ref_frame[0]) | is_golden(self.above_ref_frame[1]));
            }
            if above_intra {
                if left_single {
                    if self.left_ref_frame[0] == LAST_FRAME {
                        return 3;
                    }
                    return 4 * is_golden(self.left_ref_frame[0]);
                }
                return 1 + 2
                    * (is_golden(self.left_ref_frame[0]) | is_golden(self.left_ref_frame[1]));
            }
            if above_single && left_single {
                if self.above_ref_frame[0] == LAST_FRAME && self.left_ref_frame[0] == LAST_FRAME {
                    return 3;
                }
                if self.above_ref_frame[0] == LAST_FRAME {
                    return 4 * is_golden(self.left_ref_frame[0]);
                }
                if self.left_ref_frame[0] == LAST_FRAME {
                    return 4 * is_golden(self.above_ref_frame[0]);
                }
                return 2 * is_golden(self.above_ref_frame[0])
                    + 2 * is_golden(self.left_ref_frame[0]);
            }
            if !above_single && !left_single {
                if self.above_ref_frame == self.left_ref_frame {
                    return 3
                        * (is_golden(self.above_ref_frame[0])
                            | is_golden(self.above_ref_frame[1]));
                }
                return 2;
            }
            let ref_single = if above_single {
                self.above_ref_frame[0]
            } else {
                self.left_ref_frame[0]
            };
            let crf1 = if above_single {
                self.left_ref_frame[0]
            } else {
                self.above_ref_frame[0]
            };
            let crf2 = if above_single {
                self.left_ref_frame[1]
            } else {
                self.above_ref_frame[1]
            };
            if ref_single == GOLDEN_FRAME {
                3 + (is_golden(crf1) | is_golden(crf2))
            } else if ref_single == ALTREF_FRAME {
                is_golden(crf1) | is_golden(crf2)
            } else {
                1 + 2 * (is_golden(crf1) | is_golden(crf2))
            }
        } else if self.avail_u {
            if above_intra || (self.above_ref_frame[0] == LAST_FRAME && above_single) {
                2
            } else if above_single {
                4 * is_golden(self.above_ref_frame[0])
            } else {
                3 * (is_golden(self.above_ref_frame[0]) | is_golden(self.above_ref_frame[1]))
            }
        } else if self.avail_l {
            if left_intra || (self.left_ref_frame[0] == LAST_FRAME && left_single) {
                2
            } else if left_single {
                4 * is_golden(self.left_ref_frame[0])
            } else {
                3 * (is_golden(self.left_ref_frame[0]) | is_golden(self.left_ref_frame[1]))
            }
        } else {
            2
        }
    }

    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    fn read_ref_frames(
        &mut self,
        left_intra: bool,
        above_intra: bool,
        left_single: bool,
        above_single: bool,
    ) {
        if self.seg_active(SEG_LVL_REF_FRAME) {
            let v = self.seg.feature_data[self.segment_id][SEG_LVL_REF_FRAME];
            self.ref_frame = [u8::try_from(v).unwrap_or(INTRA_FRAME), NONE_FRAME];
            return;
        }
        let comp_mode = if self.hdr.reference_mode == REFERENCE_MODE_SELECT {
            let ctx = self.comp_mode_context(left_intra, above_intra, left_single, above_single);
            let prob = self.probs.main.comp_mode[ctx];
            let v = usize::try_from(self.binary(prob)).unwrap_or(0);
            if let Some(slot) = self
                .counts
                .comp_mode
                .get_mut(ctx)
                .and_then(|a| a.get_mut(v))
            {
                *slot += 1;
            }
            v
        } else {
            self.hdr.reference_mode
        };
        if comp_mode == COMPOUND_REFERENCE {
            let ctx = self.comp_ref_context(left_intra, above_intra, left_single, above_single);
            let prob = self.probs.main.comp_ref[ctx];
            let comp_ref = usize::try_from(self.binary(prob)).unwrap_or(0);
            if let Some(slot) = self
                .counts
                .comp_ref
                .get_mut(ctx)
                .and_then(|a| a.get_mut(comp_ref))
            {
                *slot += 1;
            }
            let idx = usize::from(self.hdr.ref_sign_bias[usize::from(self.hdr.comp_fixed_ref)]);
            self.ref_frame[idx] = self.hdr.comp_fixed_ref;
            self.ref_frame[1 - idx] = self.hdr.comp_var_ref[comp_ref];
        } else {
            let ctx1 =
                self.single_ref_p1_context(left_intra, above_intra, left_single, above_single);
            let p1 = self.binary(self.probs.main.single_ref[ctx1][0]) == 1;
            if let Some(slot) = self
                .counts
                .single_ref
                .get_mut(ctx1)
                .and_then(|a| a.get_mut(0))
                .and_then(|a| a.get_mut(usize::from(p1)))
            {
                *slot += 1;
            }
            if p1 {
                let ctx2 =
                    self.single_ref_p2_context(left_intra, above_intra, left_single, above_single);
                let p2 = self.binary(self.probs.main.single_ref[ctx2][1]) == 1;
                if let Some(slot) = self
                    .counts
                    .single_ref
                    .get_mut(ctx2)
                    .and_then(|a| a.get_mut(1))
                    .and_then(|a| a.get_mut(usize::from(p2)))
                {
                    *slot += 1;
                }
                self.ref_frame[0] = if p2 { ALTREF_FRAME } else { GOLDEN_FRAME };
            } else {
                self.ref_frame[0] = LAST_FRAME;
            }
            self.ref_frame[1] = NONE_FRAME;
        }
    }

    fn is_inside(&self, r: i32, c: i32) -> bool {
        r >= 0
            && (usize::try_from(r).unwrap_or(0)) < self.hdr.mi_rows
            && (usize::try_from(c).unwrap_or(0)) >= self.mi_col_start
            && c >= 0
            && (usize::try_from(c).unwrap_or(0)) < self.mi_col_end
    }

    // Reference-list index loop mirrors the spec §8.5.4 candidate walk.
    #[allow(clippy::needless_range_loop)]
    fn add_mv_ref_list(&mut self, ref_list: usize, count: &mut usize) {
        if *count >= 2 {
            return;
        }
        let cand = self.candidate_mvs[ref_list];
        if *count > 0 && cand == self.ref_list_mvs[0] {
            return;
        }
        self.ref_list_mvs[*count] = cand;
        *count += 1;
    }

    fn get_block_mv(&mut self, r: usize, c: usize, ref_list: usize, use_prev: bool) {
        if use_prev {
            let idx = r.saturating_mul(self.hdr.mi_cols).saturating_add(c);
            self.candidate_mvs[ref_list] = self.prev_mvs.get(idx).map_or([0, 0], |m| m[ref_list]);
            self.candidate_frames[ref_list] = self
                .prev_ref_frames
                .get(idx)
                .map_or(NONE_FRAME, |f| f[ref_list]);
        } else {
            let idx = self.grid_idx(r, c);
            self.candidate_mvs[ref_list] = self.grid.mvs[idx][ref_list];
            self.candidate_frames[ref_list] = self.grid.ref_frames[idx][ref_list];
        }
    }

    fn get_sub_block_mv(
        &mut self,
        r: usize,
        c: usize,
        ref_list: usize,
        delta_col: i32,
        block: i32,
    ) {
        let idx = if block >= 0 {
            let b = usize::try_from(block).unwrap_or(0);
            IDX_N_COLUMN_TO_SUBBLOCK[b][usize::from(delta_col == 0)]
        } else {
            3
        };
        let gidx = self.grid_idx(r, c);
        self.candidate_mvs[ref_list] = self.grid.sub_mvs[gidx][ref_list][idx];
    }

    fn clamp_mv_row(&self, mv: i32, border: i32) -> i32 {
        let bh = i32::try_from(NUM_8X8_H[self.mi_size]).unwrap_or(0);
        let top = -((i32::try_from(self.mi_row).unwrap_or(0) * MI_SIZE) * 8);
        let bottom = (((i32::try_from(self.hdr.mi_rows).unwrap_or(0))
            - bh
            - i32::try_from(self.mi_row).unwrap_or(0))
            * MI_SIZE)
            * 8;
        mv.clamp(top - border, bottom + border)
    }

    fn clamp_mv_col(&self, mv: i32, border: i32) -> i32 {
        let bw = i32::try_from(NUM_8X8_W[self.mi_size]).unwrap_or(0);
        let left_edge = -((i32::try_from(self.mi_col).unwrap_or(0) * MI_SIZE) * 8);
        let right_edge = (((i32::try_from(self.hdr.mi_cols).unwrap_or(0))
            - bw
            - i32::try_from(self.mi_col).unwrap_or(0))
            * MI_SIZE)
            * 8;
        mv.clamp(left_edge - border, right_edge + border)
    }

    fn find_mv_refs(&mut self, ref_frame_kind: u8, block: i32) {
        let mut count = 0_usize;
        let mut different_ref_found = false;
        let mut context_counter: usize = 0;
        self.ref_list_mvs = [[0, 0]; 2];
        let search = MV_REF_BLOCKS[self.mi_size];
        for entry in search.iter().take(2) {
            let cr = i32::try_from(self.mi_row).unwrap_or(0) + entry[0];
            let cc = i32::try_from(self.mi_col).unwrap_or(0) + entry[1];
            if self.is_inside(cr, cc) {
                different_ref_found = true;
                let gi = self.grid_idx(
                    usize::try_from(cr).unwrap_or(0),
                    usize::try_from(cc).unwrap_or(0),
                );
                context_counter += MODE_2_COUNTER
                    .get(usize::from(self.grid.y_modes[gi]))
                    .copied()
                    .unwrap_or(0) as usize;
                for j in 0..2 {
                    if self.grid.ref_frames[gi][j] == ref_frame_kind {
                        self.get_sub_block_mv(
                            usize::try_from(cr).unwrap_or(0),
                            usize::try_from(cc).unwrap_or(0),
                            j,
                            entry[1],
                            block,
                        );
                        self.add_mv_ref_list(j, &mut count);
                        break;
                    }
                }
            }
        }
        for entry in search.iter().skip(2) {
            let cr = i32::try_from(self.mi_row).unwrap_or(0) + entry[0];
            let cc = i32::try_from(self.mi_col).unwrap_or(0) + entry[1];
            if self.is_inside(cr, cc) {
                different_ref_found = true;
                self.if_same_ref_frame_add_mv(
                    usize::try_from(cr).unwrap_or(0),
                    usize::try_from(cc).unwrap_or(0),
                    ref_frame_kind,
                    false,
                    &mut count,
                );
            }
        }
        if self.hdr.use_prev_frame_mvs {
            self.if_same_ref_frame_add_mv(
                self.mi_row,
                self.mi_col,
                ref_frame_kind,
                true,
                &mut count,
            );
        }
        if different_ref_found {
            for entry in &search {
                let cr = i32::try_from(self.mi_row).unwrap_or(0) + entry[0];
                let cc = i32::try_from(self.mi_col).unwrap_or(0) + entry[1];
                if self.is_inside(cr, cc) {
                    self.if_diff_ref_frame_add_mv(
                        usize::try_from(cr).unwrap_or(0),
                        usize::try_from(cc).unwrap_or(0),
                        ref_frame_kind,
                        false,
                        &mut count,
                    );
                }
            }
        }
        if self.hdr.use_prev_frame_mvs {
            self.if_diff_ref_frame_add_mv(
                self.mi_row,
                self.mi_col,
                ref_frame_kind,
                true,
                &mut count,
            );
        }
        self.mode_context[usize::from(ref_frame_kind)] = COUNTER_TO_CONTEXT
            .get(context_counter)
            .copied()
            .unwrap_or(0);
        for i in 0..2 {
            self.ref_list_mvs[i][0] = self.clamp_mv_row(self.ref_list_mvs[i][0], MV_BORDER);
            self.ref_list_mvs[i][1] = self.clamp_mv_col(self.ref_list_mvs[i][1], MV_BORDER);
        }
    }

    fn if_same_ref_frame_add_mv(
        &mut self,
        r: usize,
        c: usize,
        ref_frame_kind: u8,
        use_prev: bool,
        count: &mut usize,
    ) {
        for j in 0..2 {
            self.get_block_mv(r, c, j, use_prev);
            if self.candidate_frames[j] == ref_frame_kind {
                self.add_mv_ref_list(j, count);
                return;
            }
        }
    }

    fn if_diff_ref_frame_add_mv(
        &mut self,
        r: usize,
        c: usize,
        ref_frame_kind: u8,
        use_prev: bool,
        count: &mut usize,
    ) {
        for j in 0..2 {
            self.get_block_mv(r, c, j, use_prev);
        }
        let mvs_same = self.candidate_mvs[0] == self.candidate_mvs[1];
        if self.candidate_frames[0] > INTRA_FRAME && self.candidate_frames[0] != ref_frame_kind {
            self.scale_mv(0, ref_frame_kind);
            self.add_mv_ref_list(0, count);
        }
        if self.candidate_frames[1] > INTRA_FRAME
            && self.candidate_frames[1] != ref_frame_kind
            && !mvs_same
        {
            self.scale_mv(1, ref_frame_kind);
            self.add_mv_ref_list(1, count);
        }
    }

    fn scale_mv(&mut self, ref_list: usize, ref_frame_kind: u8) {
        let cand_frame = self.candidate_frames[ref_list];
        if self.hdr.ref_sign_bias[usize::from(cand_frame)]
            != self.hdr.ref_sign_bias[usize::from(ref_frame_kind)]
        {
            self.candidate_mvs[ref_list] = [
                -self.candidate_mvs[ref_list][0],
                -self.candidate_mvs[ref_list][1],
            ];
        }
    }

    fn use_mv_hp(mv: [i32; 2]) -> bool {
        (mv[0].unsigned_abs() >> 3) < u32::try_from(COMPANDED_MVREF_THRESH).unwrap_or(0)
            && (mv[1].unsigned_abs() >> 3) < u32::try_from(COMPANDED_MVREF_THRESH).unwrap_or(0)
    }

    fn find_best_ref_mvs(&mut self, ref_list: usize) {
        let border = (BORDERINPIXELS - INTERP_EXTEND) << 3;
        for i in 0..2 {
            let mut delta = self.ref_list_mvs[i];
            if !self.hdr.allow_hp_mv || !Self::use_mv_hp(delta) {
                if delta[0] & 1 != 0 {
                    delta[0] += if delta[0] > 0 { -1 } else { 1 };
                }
                if delta[1] & 1 != 0 {
                    delta[1] += if delta[1] > 0 { -1 } else { 1 };
                }
            }
            self.ref_list_mvs[i][0] = self.clamp_mv_row(delta[0], border);
            self.ref_list_mvs[i][1] = self.clamp_mv_col(delta[1], border);
        }
        self.nearest_mvs[ref_list] = self.ref_list_mvs[0];
        self.near_mvs[ref_list] = self.ref_list_mvs[1];
        self.best_mvs[ref_list] = self.ref_list_mvs[0];
    }

    // Candidate-MV index loop mirrors the spec §8.5.4 search walk.
    #[allow(clippy::needless_range_loop)]
    fn append_sub8x8_mvs(&mut self, block: usize, ref_list: usize) {
        let ref_kind = self.ref_frame[ref_list];
        self.find_mv_refs(ref_kind, i32::try_from(block).unwrap_or(0));
        let mut sub = [[0_i32; 2]; 2];
        let mut dst = 0_usize;
        if block == 0 {
            sub[dst] = self.ref_list_mvs[0];
            dst += 1;
            sub[dst] = self.ref_list_mvs[1];
            dst += 1;
        } else if block <= 2 {
            sub[dst] = self.block_mvs[ref_list][0];
            dst += 1;
        } else {
            sub[dst] = self.block_mvs[ref_list][2];
            dst += 1;
            for idx in (0..2).rev() {
                if dst < 2 && self.block_mvs[ref_list][idx] != sub[0] {
                    sub[dst] = self.block_mvs[ref_list][idx];
                    dst += 1;
                }
            }
        }
        for n in 0..2 {
            if dst < 2 && self.ref_list_mvs[n] != sub[0] {
                sub[dst] = self.ref_list_mvs[n];
                dst += 1;
            }
        }
        if dst < 2 {
            sub[dst] = [0, 0];
        }
        self.nearest_mvs[ref_list] = sub[0];
        self.near_mvs[ref_list] = sub[1];
    }

    // Spec §8.5.4 motion-vector component reading is one normative sequence.
    #[allow(clippy::too_many_lines)]
    fn read_mv_component(&mut self, comp: usize, use_hp: bool) -> Result<i32> {
        let sign_prob = self.probs.main.mv_sign[comp];
        let sign = self.binary(sign_prob) == 1;
        if let Some(slot) = self
            .counts
            .mv_sign
            .get_mut(comp)
            .and_then(|a| a.get_mut(usize::from(sign)))
        {
            *slot += 1;
        }
        let class_probs = self.probs.main.mv_class[comp];
        let mv_class = usize::try_from(self.tree(&MV_CLASS_TREE, &|node| {
            class_probs.get(node).copied().unwrap_or(128)
        })?)
        .unwrap_or(0);
        if let Some(slot) = self
            .counts
            .mv_class
            .get_mut(comp)
            .and_then(|a| a.get_mut(mv_class))
        {
            *slot += 1;
        }
        let mag: i32 = if mv_class == 0 {
            let bit_prob = self.probs.main.mv_class0_bit[comp];
            let bit = usize::try_from(self.binary(bit_prob)).unwrap_or(0);
            if let Some(slot) = self
                .counts
                .mv_class0_bit
                .get_mut(comp)
                .and_then(|a| a.get_mut(bit))
            {
                *slot += 1;
            }
            let fr_probs = self.probs.main.mv_class0_fr[comp][bit];
            let fr = self.tree(&MV_FR_TREE, &|node| {
                fr_probs.get(node).copied().unwrap_or(128)
            })?;
            if let Some(slot) = self
                .counts
                .mv_class0_fr
                .get_mut(comp)
                .and_then(|a| a.get_mut(bit))
                .and_then(|a| a.get_mut(usize::try_from(fr).unwrap_or(0)))
            {
                *slot += 1;
            }
            let hp = if use_hp {
                let hp_prob = self.probs.main.mv_class0_hp[comp];
                let v = i32::try_from(self.binary(hp_prob)).unwrap_or(0);
                if let Some(slot) = self
                    .counts
                    .mv_class0_hp
                    .get_mut(comp)
                    .and_then(|a| a.get_mut(usize::try_from(v).unwrap_or(0)))
                {
                    *slot += 1;
                }
                v
            } else {
                1
            };
            (((i32::try_from(bit).unwrap_or(0)) << 3) | (fr << 1) | hp) + 1
        } else {
            let mut d: i32 = 0;
            for i in 0..mv_class {
                let bit_prob = self.probs.main.mv_bits[comp][i];
                let bit = i32::try_from(self.binary(bit_prob)).unwrap_or(0);
                if let Some(slot) = self
                    .counts
                    .mv_bits
                    .get_mut(comp)
                    .and_then(|a| a.get_mut(i))
                    .and_then(|a| a.get_mut(usize::try_from(bit).unwrap_or(0)))
                {
                    *slot += 1;
                }
                d |= bit << i;
            }
            let fr_probs = self.probs.main.mv_fr[comp];
            let fr = self.tree(&MV_FR_TREE, &|node| {
                fr_probs.get(node).copied().unwrap_or(128)
            })?;
            if let Some(slot) = self
                .counts
                .mv_fr
                .get_mut(comp)
                .and_then(|a| a.get_mut(usize::try_from(fr).unwrap_or(0)))
            {
                *slot += 1;
            }
            let hp = if use_hp {
                let hp_prob = self.probs.main.mv_hp[comp];
                let v = i32::try_from(self.binary(hp_prob)).unwrap_or(0);
                if let Some(slot) = self
                    .counts
                    .mv_hp
                    .get_mut(comp)
                    .and_then(|a| a.get_mut(usize::try_from(v).unwrap_or(0)))
                {
                    *slot += 1;
                }
                v
            } else {
                1
            };
            (2_i32 << (mv_class + 2)) + ((d << 3) | (fr << 1) | hp) + 1
        };
        Ok(if sign { -mag } else { mag })
    }

    fn read_mv(&mut self, ref_list: usize) -> Result<[i32; 2]> {
        let use_hp = self.hdr.allow_hp_mv && Self::use_mv_hp(self.best_mvs[ref_list]);
        let joint_probs = self.probs.main.mv_joint;
        let joint = usize::try_from(self.tree(&MV_JOINT_TREE, &|node| {
            joint_probs.get(node).copied().unwrap_or(128)
        })?)
        .unwrap_or(0);
        if let Some(slot) = self.counts.mv_joint.get_mut(joint) {
            *slot += 1;
        }
        let mut diff = [0_i32; 2];
        if joint == 2 || joint == 3 {
            diff[0] = self.read_mv_component(0, use_hp)?;
        }
        if joint == 1 || joint == 3 {
            diff[1] = self.read_mv_component(1, use_hp)?;
        }
        Ok([
            self.best_mvs[ref_list][0] + diff[0],
            self.best_mvs[ref_list][1] + diff[1],
        ])
    }

    fn assign_mv(&mut self, is_compound: bool) -> Result<[[i32; 2]; 2]> {
        let mut mvs = [[0_i32; 2]; 2];
        for i in 0..=usize::from(is_compound) {
            mvs[i] = match self.y_mode {
                NEWMV => self.read_mv(i)?,
                NEARESTMV => self.nearest_mvs[i],
                NEARMV => self.near_mvs[i],
                _ => [0, 0],
            };
        }
        Ok(mvs)
    }

    fn interp_filter_context(&self, left_intra_single: bool) -> usize {
        let _ = left_intra_single;
        let left_interp = if self.avail_l && self.left_ref_frame[0] > INTRA_FRAME {
            self.grid.interp_filters[self.grid_idx(self.mi_row, self.mi_col.saturating_sub(1))]
                as usize
        } else {
            3
        };
        let above_interp = if self.avail_u && self.above_ref_frame[0] > INTRA_FRAME {
            self.grid.interp_filters[self.grid_idx(self.mi_row.saturating_sub(1), self.mi_col)]
                as usize
        } else {
            3
        };
        if left_interp == above_interp {
            left_interp
        } else if left_interp == 3 {
            above_interp
        } else if above_interp == 3 {
            left_interp
        } else {
            3
        }
    }

    // Neighbour-single/intra flags are the spec §8.5.2 traversal inputs; block index loop mirrors the 4-subblock walk.
    #[allow(clippy::fn_params_excessive_bools, clippy::needless_range_loop)]
    fn inter_block_mode_info(
        &mut self,
        left_intra: bool,
        above_intra: bool,
        left_single: bool,
        above_single: bool,
    ) -> Result<()> {
        self.read_ref_frames(left_intra, above_intra, left_single, above_single);
        for j in 0..2 {
            if self.ref_frame[j] > INTRA_FRAME {
                self.find_mv_refs(self.ref_frame[j], -1);
                self.find_best_ref_mvs(j);
            }
        }
        let is_compound = self.ref_frame[1] > INTRA_FRAME;
        if self.seg_active(SEG_LVL_SKIP) {
            self.y_mode = ZEROMV;
        } else if self.mi_size >= BLOCK_8X8 {
            let ctx = self.mode_context[usize::from(self.ref_frame[0])];
            let probs = self.probs.main.inter_mode[ctx];
            let v = usize::try_from(self.tree(&INTER_MODE_TREE, &|node| {
                probs.get(node).copied().unwrap_or(128)
            })?)
            .unwrap_or(0);
            if let Some(slot) = self
                .counts
                .inter_mode
                .get_mut(ctx)
                .and_then(|a| a.get_mut(v))
            {
                *slot += 1;
            }
            self.y_mode = NEARESTMV + v;
        }
        if self.hdr.interpolation_filter == SWITCHABLE {
            let ctx = self.interp_filter_context(left_single);
            let probs = self.probs.main.interp_filter[ctx];
            let v = usize::try_from(self.tree(&INTERP_FILTER_TREE, &|node| {
                probs.get(node).copied().unwrap_or(128)
            })?)
            .unwrap_or(0);
            if let Some(slot) = self
                .counts
                .interp_filter
                .get_mut(ctx)
                .and_then(|a| a.get_mut(v))
            {
                *slot += 1;
            }
            self.interp_filter = v;
        } else {
            self.interp_filter = self.hdr.interpolation_filter;
        }
        if self.mi_size < BLOCK_8X8 {
            let num4_width = NUM_4X4_W[self.mi_size];
            let num4_height = NUM_4X4_H[self.mi_size];
            let mut idy = 0_usize;
            while idy < 2 {
                let mut idx = 0_usize;
                while idx < 2 {
                    if !self.seg_active(SEG_LVL_SKIP) {
                        let ctx = self.mode_context[usize::from(self.ref_frame[0])];
                        let probs = self.probs.main.inter_mode[ctx];
                        let v = usize::try_from(self.tree(&INTER_MODE_TREE, &|node| {
                            probs.get(node).copied().unwrap_or(128)
                        })?)
                        .unwrap_or(0);
                        if let Some(slot) = self
                            .counts
                            .inter_mode
                            .get_mut(ctx)
                            .and_then(|a| a.get_mut(v))
                        {
                            *slot += 1;
                        }
                        self.y_mode = NEARESTMV + v;
                    }
                    if self.y_mode == NEARESTMV || self.y_mode == NEARMV {
                        for j in 0..=usize::from(is_compound) {
                            self.append_sub8x8_mvs(idy * 2 + idx, j);
                        }
                    }
                    let mvs = self.assign_mv(is_compound)?;
                    for y2 in 0..num4_height {
                        for x2 in 0..num4_width {
                            let block = (idy + y2) * 2 + idx + x2;
                            for ref_list in 0..=usize::from(is_compound) {
                                self.block_mvs[ref_list][block] = mvs[ref_list];
                            }
                        }
                    }
                    idx += num4_width;
                }
                idy += num4_height;
            }
        } else {
            let mvs = self.assign_mv(is_compound)?;
            for ref_list in 0..=usize::from(is_compound) {
                for block in 0..4 {
                    self.block_mvs[ref_list][block] = mvs[ref_list];
                }
            }
        }
        Ok(())
    }

    fn inter_frame_mode_info(&mut self) -> Result<()> {
        self.left_ref_frame = [
            if self.avail_l {
                self.grid.ref_frames[self.grid_idx(self.mi_row, self.mi_col.saturating_sub(1))][0]
            } else {
                INTRA_FRAME
            },
            if self.avail_l {
                self.grid.ref_frames[self.grid_idx(self.mi_row, self.mi_col.saturating_sub(1))][1]
            } else {
                NONE_FRAME
            },
        ];
        self.above_ref_frame = [
            if self.avail_u {
                self.grid.ref_frames[self.grid_idx(self.mi_row.saturating_sub(1), self.mi_col)][0]
            } else {
                INTRA_FRAME
            },
            if self.avail_u {
                self.grid.ref_frames[self.grid_idx(self.mi_row.saturating_sub(1), self.mi_col)][1]
            } else {
                NONE_FRAME
            },
        ];
        let left_intra = self.left_ref_frame[0] == INTRA_FRAME;
        let above_intra = self.above_ref_frame[0] == INTRA_FRAME;
        let left_single = self.left_ref_frame[1] == NONE_FRAME;
        let above_single = self.above_ref_frame[1] == NONE_FRAME;
        self.inter_segment_id()?;
        self.read_skip();
        self.read_is_inter(left_intra, above_intra);
        let allow_tx_select = !self.skip || !self.is_inter;
        self.read_tx_size(allow_tx_select)?;
        if self.is_inter {
            self.inter_block_mode_info(left_intra, above_intra, left_single, above_single)
        } else {
            self.intra_block_mode_info()
        }
    }

    fn mode_info(&mut self) -> Result<()> {
        if self.hdr.frame_is_intra {
            self.intra_frame_mode_info()
        } else {
            self.inter_frame_mode_info()
        }
    }

    fn get_qindex(&self) -> i32 {
        if self.seg_active(SEG_LVL_ALT_Q) {
            let mut data = self.seg.feature_data[self.segment_id][SEG_LVL_ALT_Q];
            if !self.seg.abs_or_delta {
                data += self.hdr.base_q_idx;
            }
            data.clamp(0, 255)
        } else {
            self.hdr.base_q_idx
        }
    }

    fn get_dc_quant(&self, plane: usize) -> i32 {
        let bd_idx = usize::try_from(
            ((i32::try_from(self.hdr.bit_depth).unwrap_or(0) - 8) >> 1).clamp(0, 2),
        )
        .unwrap_or(0);
        let q = if plane == 0 {
            self.get_qindex() + self.hdr.delta_q_y_dc
        } else {
            self.get_qindex() + self.hdr.delta_q_uv_dc
        };
        crate::tables::DC_QLOOKUP[bd_idx][usize::try_from(q.clamp(0, 255)).unwrap_or(0)]
    }

    fn get_ac_quant(&self, plane: usize) -> i32 {
        let bd_idx = usize::try_from(
            ((i32::try_from(self.hdr.bit_depth).unwrap_or(0) - 8) >> 1).clamp(0, 2),
        )
        .unwrap_or(0);
        let q = if plane == 0 {
            self.get_qindex()
        } else {
            self.get_qindex() + self.hdr.delta_q_uv_ac
        };
        crate::tables::AC_QLOOKUP[bd_idx][usize::try_from(q.clamp(0, 255)).unwrap_or(0)]
    }

    fn scan_and_type(
        &self,
        plane: usize,
        tx_sz: usize,
        block_idx: usize,
    ) -> (&'static [u16], usize) {
        let tx_type = if plane > 0 || tx_sz == TX_32X32 {
            TX_DCT_DCT
        } else if tx_sz == TX_4X4 {
            if self.hdr.lossless || self.is_inter {
                TX_DCT_DCT
            } else if self.mi_size >= BLOCK_8X8 {
                MODE2TXFM_MAP[self.y_mode]
            } else {
                MODE2TXFM_MAP[self.sub_modes[block_idx]]
            }
        } else {
            MODE2TXFM_MAP[self.y_mode]
        };
        let scan: &'static [u16] = match tx_sz {
            TX_4X4 => {
                if tx_type == TX_ADST_DCT {
                    &crate::tables::ROW_SCAN_4X4
                } else if tx_type == TX_DCT_ADST {
                    &crate::tables::COL_SCAN_4X4
                } else {
                    &crate::tables::DEFAULT_SCAN_4X4
                }
            }
            TX_8X8 => {
                if tx_type == TX_ADST_DCT {
                    &crate::tables::ROW_SCAN_8X8
                } else if tx_type == TX_DCT_ADST {
                    &crate::tables::COL_SCAN_8X8
                } else {
                    &crate::tables::DEFAULT_SCAN_8X8
                }
            }
            TX_16X16 => {
                if tx_type == TX_ADST_DCT {
                    &crate::tables::ROW_SCAN_16X16
                } else if tx_type == TX_DCT_ADST {
                    &crate::tables::COL_SCAN_16X16
                } else {
                    &crate::tables::DEFAULT_SCAN_16X16
                }
            }
            _ => &crate::tables::DEFAULT_SCAN_32X32,
        };
        (scan, tx_type)
    }

    // Argument list mirrors spec §8.4.13 context inputs; single-letter indices follow the spec traversal.
    #[allow(
        clippy::too_many_arguments,
        clippy::many_single_char_names,
        clippy::needless_range_loop
    )]
    fn coef_context(
        &self,
        c: usize,
        pos: usize,
        plane: usize,
        tx_sz: usize,
        tx_type: usize,
        start_x: usize,
        start_y: usize,
    ) -> usize {
        if c == 0 {
            let (sx, sy) = if plane > 0 {
                (self.hdr.subsampling_x, self.hdr.subsampling_y)
            } else {
                (0, 0)
            };
            let max_x = (2 * self.hdr.mi_cols) >> sx;
            let max_y = (2 * self.hdr.mi_rows) >> sy;
            let numpts = 1_usize << tx_sz;
            let x4 = start_x >> 2;
            let y4 = start_y >> 2;
            let mut above = 0_usize;
            let mut left = 0_usize;
            for i in 0..numpts {
                if x4 + i < max_x {
                    above |= usize::from(self.above_nonzero[plane][x4 + i]);
                }
                if y4 + i < max_y {
                    left |= usize::from(self.left_nonzero[plane][y4 + i]);
                }
            }
            above + left
        } else {
            let n = 4_usize << tx_sz;
            let i = pos / n;
            let j = pos % n;
            let (nb0, nb1) = if i > 0 && j > 0 {
                let a = (i - 1) * n + j;
                let a2 = i * n + j - 1;
                if tx_type == TX_DCT_ADST {
                    (a, a)
                } else if tx_type == TX_ADST_DCT {
                    (a2, a2)
                } else {
                    (a, a2)
                }
            } else if i > 0 {
                let a = (i - 1) * n + j;
                (a, a)
            } else {
                let a = i * n + j - 1;
                (a, a)
            };
            (1 + self.token_cache[nb0] + self.token_cache[nb1]) >> 1
        }
    }

    fn pareto(node: usize, prob: u8) -> u8 {
        if node < 2 {
            return prob;
        }
        let x = (usize::from(prob) - 1) / 2;
        let hi = crate::tables::PARETO_TABLE[x][node - 2];
        if prob & 1 == 1 {
            hi
        } else {
            let hi2 = crate::tables::PARETO_TABLE[x + 1][node - 2];
            u8::try_from(u32::midpoint(u32::from(hi), u32::from(hi2))).unwrap_or(255)
        }
    }

    fn read_coef(&mut self, token: usize) -> i32 {
        let row = EXTRA_BITS[token];
        let cat = usize::try_from(row[0]).unwrap_or(0);
        let num_extra = row[1];
        let mut coef = i32::try_from(row[2]).unwrap_or(0);
        if token == DCT_VAL_CATEGORY6 {
            let bd_extra = self.hdr.bit_depth.saturating_sub(8);
            for e in 0..bd_extra {
                let high_bit = self.dec.read_bool(255);
                coef += (i32::try_from(high_bit).unwrap_or(0)) << (5 + self.hdr.bit_depth - e);
            }
        }
        for e in 0..num_extra {
            let prob = CAT_PROBS[cat][usize::try_from(e).unwrap_or(0)];
            let bit = self.dec.read_bool(prob);
            coef += (i32::try_from(bit).unwrap_or(0)) << (num_extra - 1 - e);
        }
        coef
    }

    fn tokens(
        &mut self,
        plane: usize,
        start_x: usize,
        start_y: usize,
        tx_sz: usize,
        block_idx: usize,
    ) -> Result<bool> {
        let seg_eob = 16_usize << (tx_sz << 1);
        let (scan, tx_type) = self.scan_and_type(plane, tx_sz, block_idx);
        self.cur_tx_type = tx_type;
        let plane_flag = usize::from(plane > 0);
        let inter_flag = usize::from(self.is_inter);
        let mut check_eob = true;
        let mut c = 0_usize;
        while c < seg_eob {
            let pos = usize::from(scan[c]);
            let band = if tx_sz == TX_4X4 {
                usize::from(crate::tables::COEFBAND_4X4[c])
            } else {
                usize::from(crate::tables::COEFBAND_8X8PLUS[c])
            };
            let ctx = self.coef_context(c, pos, plane, tx_sz, tx_type, start_x, start_y);
            if check_eob {
                let prob = self.probs.main.coef[tx_sz][plane_flag][inter_flag][band][ctx][0];
                let more = self.binary(prob) == 1;
                if let Some(slot) = self.counts.more_coefs[tx_sz][plane_flag][inter_flag][band][ctx]
                    .get_mut(usize::from(more))
                {
                    *slot += 1;
                }
                if !more {
                    break;
                }
            }
            let base_probs = self.probs.main.coef[tx_sz][plane_flag][inter_flag][band][ctx];
            let token = {
                let get_prob = |node: usize| -> u8 {
                    let idx = (node + 1).min(2);
                    Self::pareto(node, base_probs[idx])
                };
                usize::try_from(read_tree_with(&mut self.dec, &TOKEN_TREE, &get_prob)?).unwrap_or(0)
            };
            if let Some(slot) =
                self.counts.token[tx_sz][plane_flag][inter_flag][band][ctx].get_mut(token.min(2))
            {
                *slot += 1;
            }
            self.token_cache[pos] = ENERGY_CLASS.get(token).copied().unwrap_or(5);
            if token == ZERO_TOKEN {
                self.tokens[pos] = 0;
                check_eob = false;
            } else {
                let coef = self.read_coef(token);
                let sign_bit = self.dec.read_literal(1);
                self.tokens[pos] = if sign_bit == 1 { -coef } else { coef };
                check_eob = true;
            }
            c += 1;
        }
        let nonzero = c > 0;
        self.eob_total += u32::from(nonzero);
        for item in scan.iter().skip(c) {
            self.tokens[usize::from(*item)] = 0;
        }
        Ok(nonzero)
    }

    fn reconstruct(&mut self, plane: usize, start_x: usize, start_y: usize, tx_sz: usize) {
        let n = u32::try_from(tx_sz + 2).unwrap_or(0);
        let n0 = 1_usize << n;
        let dq_denom: i64 = if tx_sz == TX_32X32 { 2 } else { 1 };
        let ac = i64::from(self.get_ac_quant(plane));
        let dc = i64::from(self.get_dc_quant(plane));
        let mut buf = [0_i64; 1024];
        for i in 0..n0 {
            for j in 0..n0 {
                buf[i * n0 + j] = i64::from(self.tokens[i * n0 + j]) * ac / dq_denom;
            }
        }
        buf[0] = i64::from(self.tokens[0]) * dc / dq_denom;
        inv_tx_2d(&mut buf, n, self.cur_tx_type, self.hdr.lossless);
        let max_v = (1_i64 << self.hdr.bit_depth) - 1;
        for i in 0..n0 {
            for j in 0..n0 {
                let cur = i64::from(self.frame.px(plane, start_x + j, start_y + i));
                let v = (cur + buf[i * n0 + j]).clamp(0, max_v);
                self.frame.set_px(
                    plane,
                    start_x + j,
                    start_y + i,
                    u16::try_from(v).unwrap_or(u16::MAX),
                );
            }
        }
    }

    // Reference-list index loop mirrors the spec §8.5.4 candidate walk.
    #[allow(clippy::needless_range_loop)]
    fn predict_inter_plane(
        &mut self,
        plane: usize,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        block_idx: usize,
    ) -> Result<()> {
        let is_compound = self.ref_frame[1] > INTRA_FRAME;
        let mut mvs = [[0_i32; 2]; 2];
        for ref_list in 0..2 {
            if ref_list == 1 && !is_compound {
                break;
            }
            mvs[ref_list] = self.select_mv(plane, ref_list, block_idx);
        }
        let slot0 = self.hdr.ref_frame_idx[usize::from(self.ref_frame[0] - LAST_FRAME)];
        let kind1 = if self.ref_frame[1] > INTRA_FRAME {
            self.ref_frame[1]
        } else {
            self.ref_frame[0]
        };
        let slot1 = self.hdr.ref_frame_idx[usize::from(kind1 - LAST_FRAME)];
        let refs: [&FrameBuf; 2] = [
            self.ref_slots
                .get(slot0)
                .and_then(|s| s.as_deref())
                .ok_or_else(|| Error::invalid("VP9 reference slot is not initialized"))?,
            self.ref_slots
                .get(slot1)
                .and_then(|s| s.as_deref())
                .ok_or_else(|| Error::invalid("VP9 reference slot is not initialized"))?,
        ];
        predict_inter_refs(
            &mut self.frame,
            plane,
            x,
            y,
            w,
            h,
            &mvs,
            refs,
            is_compound,
            self.interp_filter,
            self.hdr.width,
            self.hdr.height,
            self.mi_row,
            self.mi_col,
            self.mi_size,
            self.hdr.mi_rows,
            self.hdr.mi_cols,
        );
        Ok(())
    }

    fn select_mv(&self, plane: usize, ref_list: usize, block_idx: usize) -> [i32; 2] {
        let bm = &self.block_mvs[ref_list];
        if plane == 0 || self.mi_size >= BLOCK_8X8 {
            return bm[block_idx];
        }
        let (sx, sy) = (self.hdr.subsampling_x, self.hdr.subsampling_y);
        if sx == 0 && sy == 0 {
            return bm[block_idx];
        }
        let q2 = |v: i32| if v < 0 { (v - 1) / 2 } else { (v + 1) / 2 };
        let q4 = |v: i32| if v < 0 { (v - 2) / 4 } else { (v + 2) / 4 };
        match (sx, sy) {
            (0, 1) => [
                q2(bm[block_idx][0] + bm[block_idx + 2][0]),
                q2(bm[block_idx][1] + bm[block_idx + 2][1]),
            ],
            (1, 0) => [
                q2(bm[block_idx][0] + bm[block_idx + 1][0]),
                q2(bm[block_idx][1] + bm[block_idx + 1][1]),
            ],
            _ => [
                q4(bm[0][0] + bm[1][0] + bm[2][0] + bm[3][0]),
                q4(bm[0][1] + bm[1][1] + bm[2][1] + bm[3][1]),
            ],
        }
    }

    // Residual decoding follows the spec §8.5.3 block sequence linearly.
    #[allow(clippy::too_many_lines)]
    fn residual(&mut self) -> Result<()> {
        let bsize = if self.mi_size < BLOCK_8X8 {
            BLOCK_8X8
        } else {
            self.mi_size
        };
        for plane in 0..3 {
            let tx_sz = if plane > 0 {
                uv_tx_size(
                    self.mi_size,
                    self.tx_size,
                    self.hdr.subsampling_x,
                    self.hdr.subsampling_y,
                )
            } else {
                self.tx_size
            };
            let step = 1_usize << tx_sz;
            let (sub_x, sub_y) = if plane > 0 {
                (self.hdr.subsampling_x, self.hdr.subsampling_y)
            } else {
                (0, 0)
            };
            let plane_sz = plane_block_size(bsize, sub_x, sub_y);
            if plane_sz == BLOCK_INVALID {
                return Err(Error::invalid("VP9 chroma plane block size is invalid"));
            }
            let num4_width = NUM_4X4_W[plane_sz];
            let num4_height = NUM_4X4_H[plane_sz];
            let base_x = (self.mi_col * 8) >> sub_x;
            let base_y = (self.mi_row * 8) >> sub_y;
            if self.is_inter {
                if self.mi_size < BLOCK_8X8 {
                    for yy in 0..num4_height {
                        for xx in 0..num4_width {
                            self.predict_inter_plane(
                                plane,
                                base_x + 4 * xx,
                                base_y + 4 * yy,
                                4,
                                4,
                                yy * num4_width + xx,
                            )?;
                        }
                    }
                } else {
                    self.predict_inter_plane(
                        plane,
                        base_x,
                        base_y,
                        num4_width * 4,
                        num4_height * 4,
                        0,
                    )?;
                }
            }
            let max_x = (self.hdr.mi_cols * 8) >> sub_x;
            let max_y = (self.hdr.mi_rows * 8) >> sub_y;
            let mut block_idx = 0_usize;
            let mut yy = 0_usize;
            while yy < num4_height {
                let mut xx = 0_usize;
                while xx < num4_width {
                    let start_x = base_x + 4 * xx;
                    let start_y = base_y + 4 * yy;
                    let mut nonzero = false;
                    if start_x < max_x && start_y < max_y {
                        if !self.is_inter {
                            let mode = if plane > 0 {
                                self.uv_mode
                            } else if self.mi_size >= BLOCK_8X8 {
                                self.y_mode
                            } else {
                                self.sub_modes[block_idx]
                            };
                            predict_intra(
                                &mut self.frame,
                                plane,
                                start_x,
                                start_y,
                                self.avail_l || xx > 0,
                                self.avail_u || yy > 0,
                                xx + step < num4_width,
                                tx_sz,
                                mode,
                                self.hdr.mi_cols,
                                self.hdr.mi_rows,
                            );
                        }
                        if !self.skip {
                            nonzero = self.tokens(plane, start_x, start_y, tx_sz, block_idx)?;
                            self.reconstruct(plane, start_x, start_y, tx_sz);
                        }
                    }
                    for i in 0..step {
                        if let Some(slot) = self.above_nonzero[plane].get_mut((start_x >> 2) + i) {
                            *slot = u8::from(nonzero);
                        }
                        if let Some(slot) = self.left_nonzero[plane].get_mut((start_y >> 2) + i) {
                            *slot = u8::from(nonzero);
                        }
                    }
                    block_idx += 1;
                    xx += step;
                }
                yy += step;
            }
        }
        Ok(())
    }

    fn decode_block(&mut self, r: usize, c: usize, subsize: usize) -> Result<()> {
        self.mi_row = r;
        self.mi_col = c;
        self.mi_size = subsize;
        self.avail_u = r > 0;
        self.avail_l = c > self.mi_col_start;
        self.mode_info()?;
        self.eob_total = 0;
        self.residual()?;
        if self.is_inter && subsize >= BLOCK_8X8 && self.eob_total == 0 {
            self.skip = true;
        }
        let bw = NUM_8X8_W[subsize];
        let bh = NUM_8X8_H[subsize];
        for yy in 0..bh {
            for xx in 0..bw {
                let gi = self.grid_idx(r + yy, c + xx);
                if gi >= self.grid.skips.len() {
                    continue;
                }
                self.grid.skips[gi] = u8::from(self.skip);
                self.grid.tx_sizes[gi] = u8::try_from(self.tx_size).unwrap_or(0);
                self.grid.mi_sizes[gi] = u8::try_from(self.mi_size).unwrap_or(0);
                self.grid.y_modes[gi] = u16::try_from(self.y_mode).unwrap_or(0);
                self.grid.segment_ids[gi] = u8::try_from(self.segment_id).unwrap_or(0);
                self.grid.ref_frames[gi] = self.ref_frame;
                if self.is_inter {
                    self.grid.interp_filters[gi] = u8::try_from(self.interp_filter).unwrap_or(0);
                    for ref_list in 0..2 {
                        self.grid.mvs[gi][ref_list] = self.block_mvs[ref_list][3];
                        for b in 0..4 {
                            self.grid.sub_mvs[gi][ref_list][b] = self.block_mvs[ref_list][b];
                        }
                    }
                } else {
                    for b in 0..4 {
                        self.grid.sub_modes[gi][b] = u8::try_from(self.sub_modes[b]).unwrap_or(0);
                    }
                }
                if let Some(slot) = self.cur_segment_ids.get_mut(gi) {
                    *slot = u8::try_from(self.segment_id).unwrap_or(0);
                }
            }
        }
        Ok(())
    }

    // Partition recursion mirrors the spec §5.11.2 block walk.
    #[allow(clippy::too_many_lines)]
    fn decode_partition(&mut self, r: usize, c: usize, bsize: usize) -> Result<()> {
        if r >= self.hdr.mi_rows || c >= self.hdr.mi_cols {
            return Ok(());
        }
        let num8x8 = NUM_8X8_W[bsize];
        let half = num8x8 >> 1;
        let has_rows = r + half < self.hdr.mi_rows;
        let has_cols = c + half < self.hdr.mi_cols;
        // Partition context (§9.3.2).
        let bsl = usize::try_from(MI_WIDTH_LOG2[bsize]).unwrap_or(0);
        let boffset =
            (usize::try_from(MI_WIDTH_LOG2[BLOCK_64X64]).unwrap_or(0)).saturating_sub(bsl);
        let mut above_or: u32 = 0;
        let mut left_or: u32 = 0;
        for i in 0..num8x8 {
            above_or |= u32::from(self.above_partition.get(c + i).copied().unwrap_or(0));
            left_or |= u32::from(self.left_partition.get(r + i).copied().unwrap_or(0));
        }
        let above_bit = usize::from((above_or >> boffset) & 1 == 1);
        let left_bit = usize::from((left_or >> boffset) & 1 == 1);
        let ctx = bsl * 4 + left_bit * 2 + above_bit;
        let partition = if has_rows && has_cols {
            let probs = if self.hdr.frame_is_intra {
                self.probs.main.kf_partition[ctx]
            } else {
                self.probs.main.partition[ctx]
            };
            let v = usize::try_from(self.tree(&PARTITION_TREE, &|node| {
                probs.get(node).copied().unwrap_or(128)
            })?)
            .unwrap_or(0);
            if let Some(slot) = self
                .counts
                .partition
                .get_mut(ctx)
                .and_then(|a| a.get_mut(v))
            {
                *slot += 1;
            }
            v
        } else if has_cols {
            let p = self.probs.main.kf_partition[ctx][1];
            let _ = p;
            let prob = if self.hdr.frame_is_intra {
                self.probs.main.kf_partition[ctx][1]
            } else {
                self.probs.main.partition[ctx][1]
            };
            let v = usize::try_from(self.binary(prob)).unwrap_or(0);
            let partition = partition_from_cols(v);
            if let Some(slot) = self
                .counts
                .partition
                .get_mut(ctx)
                .and_then(|a| a.get_mut(partition))
            {
                *slot += 1;
            }
            partition
        } else if has_rows {
            let prob = if self.hdr.frame_is_intra {
                self.probs.main.kf_partition[ctx][2]
            } else {
                self.probs.main.partition[ctx][2]
            };
            let v = usize::try_from(self.binary(prob)).unwrap_or(0);
            let partition = partition_from_rows(v);
            if let Some(slot) = self
                .counts
                .partition
                .get_mut(ctx)
                .and_then(|a| a.get_mut(partition))
            {
                *slot += 1;
            }
            partition
        } else {
            PARTITION_SPLIT
        };
        let subsize = SUBSIZE_LOOKUP[partition][bsize];
        if subsize == BLOCK_INVALID {
            return Err(Error::invalid(
                "VP9 partition choice is invalid for block size",
            ));
        }
        if subsize < BLOCK_8X8 || partition == PARTITION_NONE {
            self.decode_block(r, c, subsize)?;
        } else if partition == PARTITION_HORZ {
            self.decode_block(r, c, subsize)?;
            if has_rows {
                self.decode_block(r + half, c, subsize)?;
            }
        } else if partition == PARTITION_VERT {
            self.decode_block(r, c, subsize)?;
            if has_cols {
                self.decode_block(r, c + half, subsize)?;
            }
        } else {
            self.decode_partition(r, c, subsize)?;
            self.decode_partition(r, c + half, subsize)?;
            self.decode_partition(r + half, c, subsize)?;
            self.decode_partition(r + half, c + half, subsize)?;
        }
        if bsize == BLOCK_8X8 || partition != PARTITION_SPLIT {
            let wv = u8::try_from(15_u16 >> B_WIDTH_LOG2[subsize]).unwrap_or(0);
            let hv = u8::try_from(15_u16 >> B_HEIGHT_LOG2[subsize]).unwrap_or(0);
            for i in 0..num8x8 {
                if let Some(slot) = self.above_partition.get_mut(c + i) {
                    *slot = wv;
                }
                if let Some(slot) = self.left_partition.get_mut(r + i) {
                    *slot = hv;
                }
            }
        }
        Ok(())
    }

    fn decode_tile(&mut self) -> Result<()> {
        let mut r = self.mi_row_start;
        while r < self.mi_row_end {
            self.clear_left_context();
            let mut c = self.mi_col_start;
            while c < self.mi_col_end {
                self.decode_partition(r, c, BLOCK_64X64)?;
                c += 8;
            }
            r += 8;
        }
        Ok(())
    }
}

fn partition_from_cols(v: usize) -> usize {
    // cols_partition_tree { -HORZ(1), -SPLIT(3) }: bit 0 -> HORZ, bit 1 -> SPLIT.
    if v == 0 {
        PARTITION_HORZ
    } else {
        PARTITION_SPLIT
    }
}

fn partition_from_rows(v: usize) -> usize {
    if v == 0 {
        PARTITION_VERT
    } else {
        PARTITION_SPLIT
    }
}

fn get_tile_offset(tile_num: usize, mis: usize, log2: u32) -> usize {
    let sbs = (mis + 7) >> 3;
    let offset = ((tile_num * sbs) >> log2) << 3;
    offset.min(mis)
}

/// Narrow a decoded frame buffer into the public frame type.
fn narrow_frame(frame: &FrameBuf, pts: Option<i64>) -> Result<crate::DecodedFrame> {
    let bit_depth = frame.bit_depth;
    let mut planes: Vec<Vec<u8>> = Vec::with_capacity(3);
    let mut strides: Vec<usize> = Vec::with_capacity(3);
    for plane in 0..3 {
        let (w, h) = plane_dims(frame, plane);
        let mut out: Vec<u8> = Vec::new();
        if bit_depth <= 8 {
            let need = w.saturating_mul(h);
            if out.try_reserve_exact(need).is_err() {
                return Err(Error::invalid("VP9 output plane allocation failed"));
            }
            for yy in 0..h {
                for xx in 0..w {
                    let v = frame.px(plane, xx, yy);
                    out.push(u8::try_from(v).unwrap_or(u8::MAX));
                }
            }
            strides.push(w);
        } else {
            let need = w.saturating_mul(h).saturating_mul(2);
            if out.try_reserve_exact(need).is_err() {
                return Err(Error::invalid("VP9 output plane allocation failed"));
            }
            for yy in 0..h {
                for xx in 0..w {
                    let v = frame.px(plane, xx, yy);
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            strides.push(w.saturating_mul(2));
        }
        planes.push(out);
    }
    Ok(crate::DecodedFrame {
        width: frame.width,
        height: frame.height,
        bit_depth,
        subsampling_x: frame.subsampling_x,
        subsampling_y: frame.subsampling_y,
        planes,
        strides,
        pts,
    })
}

fn plane_dims(frame: &FrameBuf, plane: usize) -> (usize, usize) {
    let w = usize::try_from(frame.width).unwrap_or(0);
    let h = usize::try_from(frame.height).unwrap_or(0);
    if plane == 0 {
        (w, h)
    } else {
        (
            (w + (usize::try_from(frame.subsampling_x).unwrap_or(0))) >> frame.subsampling_x,
            (h + (usize::try_from(frame.subsampling_y).unwrap_or(0))) >> frame.subsampling_y,
        )
    }
}

impl DecoderState {
    /// Decode one coded frame (no superframe splitting). Returns the visible
    /// frame if the coded frame shows one. On failure the decoder state is
    /// restored to its pre-frame snapshot, so a caller may continue with the
    /// next packet after an error (the pipeline drops the decoder instead).
    pub(crate) fn decode_coded_frame(
        &mut self,
        data: &[u8],
        pts: Option<i64>,
    ) -> Result<Option<crate::DecodedFrame>> {
        fn fallible_clone<T: Copy>(src: &[T]) -> Result<Vec<T>> {
            let mut v: Vec<T> = Vec::new();
            v.try_reserve_exact(src.len())
                .map_err(|_| Error::invalid("VP9 decoder snapshot allocation failed"))?;
            v.extend_from_slice(src);
            Ok(v)
        }
        let snapshot = (
            self.probs.clone(),
            self.seg.clone(),
            self.counts.clone(),
            self.lf_ref_deltas,
            self.lf_mode_deltas,
            self.ref_sign_bias,
            fallible_clone(&self.prev_segment_ids)?,
            fallible_clone(&self.cur_segment_ids)?,
            fallible_clone(&self.prev_mvs)?,
            fallible_clone(&self.prev_ref_frames)?,
            self.have_prev_dims,
            self.prev_width,
            self.prev_height,
            self.prev_show_frame_at_compute,
            self.last_was_key,
            self.started,
            self.seq_bit_depth,
            self.seq_color_space,
            self.seq_color_range,
            self.seq_subsampling_x,
            self.seq_subsampling_y,
        );
        match self.decode_coded_frame_inner(data, pts) {
            Ok(frame) => Ok(frame),
            Err(err) => {
                let (
                    probs,
                    seg,
                    counts,
                    lf_ref_deltas,
                    lf_mode_deltas,
                    ref_sign_bias,
                    prev_segment_ids,
                    cur_segment_ids,
                    prev_mvs,
                    prev_ref_frames,
                    have_prev_dims,
                    prev_width,
                    prev_height,
                    prev_show_frame_at_compute,
                    last_was_key,
                    started,
                    seq_bit_depth,
                    seq_color_space,
                    seq_color_range,
                    seq_subsampling_x,
                    seq_subsampling_y,
                ) = snapshot;
                self.probs = probs;
                self.seg = seg;
                self.counts = counts;
                self.lf_ref_deltas = lf_ref_deltas;
                self.lf_mode_deltas = lf_mode_deltas;
                self.ref_sign_bias = ref_sign_bias;
                self.prev_segment_ids = prev_segment_ids;
                self.cur_segment_ids = cur_segment_ids;
                self.prev_mvs = prev_mvs;
                self.prev_ref_frames = prev_ref_frames;
                self.have_prev_dims = have_prev_dims;
                self.prev_width = prev_width;
                self.prev_height = prev_height;
                self.prev_show_frame_at_compute = prev_show_frame_at_compute;
                self.last_was_key = last_was_key;
                self.started = started;
                self.seq_bit_depth = seq_bit_depth;
                self.seq_color_space = seq_color_space;
                self.seq_color_range = seq_color_range;
                self.seq_subsampling_x = seq_subsampling_x;
                self.seq_subsampling_y = seq_subsampling_y;
                Err(err)
            }
        }
    }

    // Frame decode orchestrates header, tiles and output in spec order.
    #[allow(clippy::too_many_lines)]
    fn decode_coded_frame_inner(
        &mut self,
        data: &[u8],
        pts: Option<i64>,
    ) -> Result<Option<crate::DecodedFrame>> {
        let mut hdr = self.parse_uncompressed_header(data)?;
        if hdr.show_existing {
            let slot = self.ref_frame(hdr.frame_to_show)?;
            let (w, h, bd, sx, sy) = (
                slot.width,
                slot.height,
                slot.bit_depth,
                slot.subsampling_x,
                slot.subsampling_y,
            );
            let _ = (w, h, bd, sx, sy);
            return Ok(Some(narrow_frame(slot, pts)?));
        }
        // Validate dimensions before allocating anything (R-MEM-02/03).
        if hdr.width == 0
            || hdr.height == 0
            || hdr.width > MAX_DIMENSION
            || hdr.height > MAX_DIMENSION
        {
            return Err(Error::invalid("VP9 frame dimensions are out of range"));
        }
        let pixels = u64::from(hdr.width).saturating_mul(u64::from(hdr.height));
        if pixels > MAX_PIXELS {
            return Err(Error::invalid(
                "VP9 frame pixel count exceeds the decoder cap",
            ));
        }
        // Reference scaling bounds: the resampling scale factor
        // (16 * reference / current, in 1/16ths) must lie in [1, 32], i.e.
        // current <= 16 * reference and reference <= 2 * current per axis.
        // Outside this range the resampling intermediate in
        // predict_block_from_ref grows without bound (step_y >> 16).
        if !hdr.frame_is_intra {
            for i in 0..3 {
                let (rw, rh) = self.ref_dims(hdr.ref_frame_idx[i]);
                if rw == 0 || rh == 0 {
                    continue;
                }
                let (cw, ch) = (u64::from(hdr.width), u64::from(hdr.height));
                let (rw, rh) = (u64::from(rw), u64::from(rh));
                if rw > 2 * cw || cw > 16 * rw || rh > 2 * ch || ch > 16 * rh {
                    return Err(Error::invalid(
                        "VP9 reference frame scaling ratio is out of range",
                    ));
                }
            }
        }
        if hdr.header_size == 0 {
            return Err(Error::invalid("VP9 frame has an empty compressed header"));
        }
        let comp_start = hdr.uncompressed_bytes;
        let comp_end = comp_start
            .checked_add(hdr.header_size)
            .ok_or_else(|| Error::invalid("VP9 header size overflow"))?;
        if comp_end > data.len() {
            return Err(Error::invalid("VP9 compressed header overruns the frame"));
        }
        let ctx_idx = hdr.frame_context_idx;
        self.probs.load_probs(ctx_idx);
        self.probs.load_probs2(ctx_idx);
        self.counts = Counts::default();
        {
            let mut dec = BoolDecoder::new(&data[comp_start..comp_end])?;
            self.parse_compressed_header(&mut hdr, &mut dec)?;
            dec.exit_bool()?;
        }

        // Tile decode.
        let n_mi = hdr.mi_cols.saturating_mul(hdr.mi_rows);
        let frame_buf = FrameBuf::new(
            hdr.width,
            hdr.height,
            hdr.bit_depth,
            hdr.subsampling_x,
            hdr.subsampling_y,
        )?;
        let (frame, grid, probs, counts, cur_segment_ids) = {
            let mut ctx = TileCtx {
                probs: self.probs.clone(),
                counts: std::mem::take(&mut self.counts),
                seg: self.seg.clone(),
                ref_slots: &self.ref_slots,
                prev_mvs: &self.prev_mvs,
                prev_ref_frames: &self.prev_ref_frames,
                prev_segment_ids: self.prev_segment_ids.clone(),
                cur_segment_ids: std::mem::take(&mut self.cur_segment_ids),
                hdr: hdr.clone(),
                frame: frame_buf,
                dec: BoolDecoder::new(&[0_u8; 1])?,
                grid: ModeGrid::new(n_mi)?,
                above_nonzero: vec![vec![0; hdr.mi_cols.saturating_mul(2)]; 3],
                left_nonzero: vec![vec![0; hdr.mi_rows.saturating_mul(2)]; 3],
                above_partition: vec![0; hdr.sb64_cols.saturating_mul(8)],
                left_partition: vec![0; hdr.sb64_rows.saturating_mul(8)],
                above_seg_pred: vec![0; hdr.mi_cols],
                left_seg_pred: vec![0; hdr.mi_rows],
                mi_col_start: 0,
                mi_col_end: 0,
                mi_row_start: 0,
                mi_row_end: 0,
                mi_row: 0,
                mi_col: 0,
                mi_size: BLOCK_8X8,
                avail_u: false,
                avail_l: false,
                segment_id: 0,
                skip: false,
                tx_size: 0,
                is_inter: false,
                y_mode: DC_PRED,
                uv_mode: DC_PRED,
                sub_modes: [DC_PRED; 4],
                ref_frame: [INTRA_FRAME, NONE_FRAME],
                interp_filter: EIGHTTAP,
                block_mvs: [[[0, 0]; 4]; 2],
                best_mvs: [[0, 0]; 2],
                nearest_mvs: [[0, 0]; 2],
                near_mvs: [[0, 0]; 2],
                ref_list_mvs: [[0, 0]; 2],
                candidate_mvs: [[0, 0]; 2],
                candidate_frames: [NONE_FRAME; 2],
                mode_context: [0; 4],
                left_ref_frame: [INTRA_FRAME, NONE_FRAME],
                above_ref_frame: [INTRA_FRAME, NONE_FRAME],
                tokens: [0; 1024],
                token_cache: [0; 1024],
                cur_tx_type: TX_DCT_DCT,
                eob_total: 0,
            };
            ctx.clear_above_context();
            let tile_cols = 1_usize << hdr.tile_cols_log2;
            let tile_rows = 1_usize << hdr.tile_rows_log2;
            let mut pos = comp_end;
            let mut remaining = data.len().saturating_sub(pos);
            for tile_row in 0..tile_rows {
                for tile_col in 0..tile_cols {
                    let last_tile = tile_row == tile_rows - 1 && tile_col == tile_cols - 1;
                    let tile_size = if last_tile {
                        remaining
                    } else {
                        let bytes = data
                            .get(pos..pos.saturating_add(4))
                            .ok_or_else(|| Error::invalid("VP9 tile size overruns the frame"))?;
                        let v = usize::try_from(u32::from_be_bytes([
                            bytes[0], bytes[1], bytes[2], bytes[3],
                        ]))
                        .unwrap_or(0);
                        pos = pos.saturating_add(4);
                        remaining = remaining
                            .checked_sub(v.saturating_add(4))
                            .ok_or_else(|| Error::invalid("VP9 tile size exceeds the frame"))?;
                        v
                    };
                    let tile_end = pos
                        .checked_add(tile_size)
                        .ok_or_else(|| Error::invalid("VP9 tile end overflow"))?;
                    if tile_end > data.len() {
                        return Err(Error::invalid("VP9 tile overruns the frame"));
                    }
                    ctx.mi_row_start = get_tile_offset(tile_row, hdr.mi_rows, hdr.tile_rows_log2);
                    ctx.mi_row_end = get_tile_offset(tile_row + 1, hdr.mi_rows, hdr.tile_rows_log2);
                    ctx.mi_col_start = get_tile_offset(tile_col, hdr.mi_cols, hdr.tile_cols_log2);
                    ctx.mi_col_end = get_tile_offset(tile_col + 1, hdr.mi_cols, hdr.tile_cols_log2);
                    ctx.dec = BoolDecoder::new(&data[pos..tile_end])?;
                    ctx.decode_tile()?;
                    ctx.dec.exit_bool()?;
                    pos = tile_end;
                }
            }

            (
                ctx.frame,
                ctx.grid,
                ctx.probs,
                ctx.counts,
                ctx.cur_segment_ids,
            )
        };
        self.probs = probs;
        self.counts = counts;
        self.cur_segment_ids = cur_segment_ids;

        // refresh_probs (after tiles, before loop filter; independent).
        if !hdr.error_resilient && !hdr.frame_parallel {
            self.probs.load_probs(ctx_idx);
            let last_key = self.last_was_key;
            self.probs
                .adapt_coef_probs(&self.counts, hdr.frame_is_intra, last_key);
            if !hdr.frame_is_intra {
                self.probs.load_probs2(ctx_idx);
                self.probs.adapt_noncoef_probs(
                    &self.counts,
                    hdr.interpolation_filter == SWITCHABLE,
                    hdr.tx_mode == TX_MODE_SELECT,
                    hdr.allow_hp_mv,
                );
            }
        }
        if hdr.refresh_frame_context {
            self.probs.save_probs(ctx_idx);
        }

        // Loop filter.
        let mut frame = frame;
        if hdr.lf_level > 0 {
            let levels = LevelLookup::build(
                hdr.lf_level,
                hdr.seg_enabled,
                &self.seg.feature_enabled,
                &self.seg.feature_data,
                self.seg.abs_or_delta,
                hdr.lf_delta_enabled,
                hdr.lf_delta_update,
                &self.lf_ref_deltas,
                self.lf_mode_deltas,
            );
            let lf_info = LfModeInfo {
                mi_sizes: grid.mi_sizes.iter().map(|v| usize::from(*v)).collect(),
                tx_sizes: grid.tx_sizes.iter().map(|v| usize::from(*v)).collect(),
                skips: grid.skips.clone(),
                y_modes: grid.y_modes.iter().map(|v| usize::from(*v)).collect(),
                ref_frames: grid.ref_frames.clone(),
                segment_ids: grid.segment_ids.clone(),
                mi_cols: hdr.mi_cols,
                mi_rows: hdr.mi_rows,
            };
            loop_filter(
                &mut frame,
                &lf_info,
                &levels,
                hdr.lf_sharpness,
                hdr.lf_delta_update,
            );
        }

        // Segmentation map persistence (spec section 8.1 step 3).
        if hdr.seg_enabled && hdr.seg_update_map {
            self.prev_segment_ids.clone_from(&self.cur_segment_ids);
        }

        let output = if hdr.show_frame {
            Some(narrow_frame(&frame, pts)?)
        } else {
            None
        };

        // Reference frame update (spec section 8.10). All slots refreshed by
        // this frame share one Arc buffer instead of deep-cloning the planes
        // into each slot (a keyframe refreshes all 8 slots).
        if hdr.refresh_flags != 0 {
            let shared = Arc::new(frame);
            for i in 0..NUM_REF_FRAMES {
                if (hdr.refresh_flags >> i) & 1 == 1
                    && let Some(slot) = self.ref_slots.get_mut(i)
                {
                    *slot = Some(Arc::clone(&shared));
                }
            }
        }
        self.prev_mvs.clone_from(&grid.mvs);
        self.prev_ref_frames.clone_from(&grid.ref_frames);
        self.last_was_key = hdr.is_key_frame;
        self.started = true;
        Ok(output)
    }
}

/// Split a container packet into coded frames, honouring the superframe
/// index (spec Annex B) when present and consistent.
#[must_use]
pub(crate) fn split_superframe(data: &[u8]) -> Vec<&[u8]> {
    let Some(&last) = data.last() else {
        return vec![data];
    };
    if last & 0xE0 != 0xC0 {
        return vec![data];
    }
    let sz_bytes = usize::from((last >> 3) & 0x3) + 1;
    let num_frames = usize::from(last & 0x7) + 1;
    let index_size = 2usize.saturating_add(num_frames.saturating_mul(sz_bytes));
    if index_size > data.len() || index_size < 2 {
        return vec![data];
    }
    let index_start = data.len() - index_size;
    if data[index_start] != last {
        return vec![data];
    }
    let sizes_start = index_start + 1;
    let mut frames = Vec::with_capacity(num_frames);
    let mut offset = 0_usize;
    for i in 0..num_frames {
        let sz_off = sizes_start + i * sz_bytes;
        let Some(sz_bytes_slice) = data.get(sz_off..sz_off.saturating_add(sz_bytes)) else {
            return vec![data];
        };
        let mut size = 0_usize;
        // Sizes are little-endian in the superframe index (libvpx).
        for (k, b) in sz_bytes_slice.iter().enumerate() {
            size |= (usize::from(*b)) << (8 * k);
        }
        let Some(frame) = data.get(offset..offset.saturating_add(size)) else {
            return vec![data];
        };
        frames.push(frame);
        offset = offset.saturating_add(size);
    }
    if offset != index_start {
        return vec![data];
    }
    frames
}

/// Peek whether a coded frame would be displayed (`show_frame` or
/// `show_existing_frame`), reading only the leading uncompressed-header
/// bits. Any parse shortfall defaults to `true` so a malformed frame still
/// reaches the decoder's own error path instead of being silently dropped.
fn peek_displayable(data: &[u8]) -> bool {
    fn peek(data: &[u8]) -> Option<bool> {
        let mut rd = BitReader::new(data);
        if rd.read_bits(2).ok()? != FRAME_MARKER {
            return Some(true);
        }
        let profile_low = rd.read_bits(1).ok()?;
        let profile_high = rd.read_bits(1).ok()?;
        if ((profile_high << 1) | profile_low) == 3 {
            rd.read_bits(1).ok()?; // reserved_zero (profile 3)
        }
        if rd.read_bits(1).ok()? == 1 {
            return Some(true); // show_existing_frame
        }
        rd.read_bits(1).ok()?; // frame_type (= key frame)
        Some(rd.read_bits(1).ok()? == 1) // show_frame
    }
    peek(data).unwrap_or(true)
}

/// Stateful VP9 decoder with a push/pull API.
#[derive(Debug, Default)]
pub struct Vp9Decoder {
    state: DecoderState,
    // (packet bytes, pts, suppress_output): suppressed superframe layers
    // still decode (updating references) but their frames are not emitted.
    pending: std::collections::VecDeque<(Vec<u8>, Option<i64>, bool)>,
    ready: std::collections::VecDeque<crate::DecodedFrame>,
    flushed: bool,
}

impl Vp9Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Queue one container packet (a coded frame or a superframe).
    ///
    /// # Errors
    /// Returns [`Error::Invalid`] for malformed bitstreams and
    /// propagates header-decode failures; see [`next_frame`](Self::next_frame).
    pub fn push(&mut self, data: &[u8], pts: Option<i64>) -> Result<()> {
        let parts = split_superframe(data);
        // Spatial-scalability superframes may carry several shown layers;
        // only the last displayable frame is output, earlier shown layers
        // still decode (they update references) but are suppressed.
        let shown: Vec<bool> = parts.iter().map(|part| peek_displayable(part)).collect();
        let last_shown = shown.iter().rposition(|&shown_flag| shown_flag);
        for (idx, sub) in parts.iter().enumerate() {
            let suppress = matches!(last_shown, Some(last) if idx < last && shown[idx]);
            let mut owned: Vec<u8> = Vec::new();
            owned
                .try_reserve_exact(sub.len())
                .map_err(|_| Error::invalid("VP9 packet allocation failed"))?;
            owned.extend_from_slice(sub);
            self.pending.push_back((owned, pts, suppress));
        }
        Ok(())
    }

    /// Take the next visible frame: `Again` when more input is needed,
    /// `Eof` after [`Vp9Decoder::flush`] once drained.
    ///
    /// # Errors
    /// Returns [`Error::Again`] when more input is needed,
    /// [`Error::Eof`] after [`flush`](Self::flush) once drained, and
    /// [`Error::Invalid`] for malformed bitstreams.
    pub fn next_frame(&mut self) -> Result<crate::DecodedFrame> {
        loop {
            if let Some(frame) = self.ready.pop_front() {
                return Ok(frame);
            }
            let Some((data, pts, suppress_output)) = self.pending.pop_front() else {
                return Err(if self.flushed {
                    Error::Eof
                } else {
                    Error::Again
                });
            };
            match self.state.decode_coded_frame(&data, pts) {
                Ok(Some(frame)) => {
                    if !suppress_output {
                        self.ready.push_back(frame);
                    }
                }
                Ok(None) => {}
                Err(err) => return Err(err),
            }
        }
    }

    /// Signal end of input; remaining frames drain, then `Eof`.
    pub fn flush(&mut self) {
        self.flushed = true;
    }
}
