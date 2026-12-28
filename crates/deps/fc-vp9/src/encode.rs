//! VP9 intra encoder: profile-0 keyframes with RD partition/mode search,
//! every frame error-resilient (probability tables stay at spec defaults,
//! so the encoder and decoder share exactly the probabilities the format
//! mandates for that mode). Forward transforms are exact numerical
//! inverses of the spec's inverse-transform linear maps.

use crate::bits::BoolEncoder;
use crate::consts::{
    B_HEIGHT_LOG2, B_WIDTH_LOG2, BLOCK_8X8, BLOCK_64X64, BLOCK_DIMS, BLOCK_INVALID, CAT_PROBS,
    DC_PRED, ENERGY_CLASS, EXTRA_BITS, H_PRED, INTRA_MODE_TREE, MAX_DIMENSION, MAX_PIXELS,
    MAX_TXSIZE_LOOKUP, MI_WIDTH_LOG2, MODE2TXFM_MAP, NUM_4X4_H, NUM_4X4_W, NUM_8X8_H, NUM_8X8_W,
    PARTITION_HORZ, PARTITION_NONE, PARTITION_SPLIT, PARTITION_TREE, PARTITION_VERT,
    SUBSIZE_LOOKUP, TM_PRED, TOKEN_TREE, TX_4X4, TX_8X8, TX_16X16, TX_32X32, TX_ADST_ADST,
    TX_ADST_DCT, TX_DCT_ADST, TX_DCT_DCT, TX_MODE_ALLOW_32X32, TX_MODE_ONLY_4X4, TX_MODE_SELECT,
    TX_MODE_TO_BIGGEST, TX_SIZE_8_TREE, TX_SIZE_16_TREE, TX_SIZE_32_TREE, V_PRED,
};
use crate::error::{Error, Result};
use crate::loopfilter::{plane_block_size, uv_tx_size};
use crate::predict::{FrameBuf, predict_intra};
use crate::probs::ProbGroup;
use crate::tables::{
    AC_QLOOKUP, COEFBAND_4X4, COEFBAND_8X8PLUS, COL_SCAN_4X4, COL_SCAN_8X8, COL_SCAN_16X16,
    DC_QLOOKUP, DEFAULT_SCAN_4X4, DEFAULT_SCAN_8X8, DEFAULT_SCAN_16X16, DEFAULT_SCAN_32X32,
    DEFAULT_SKIP_PROB, DEFAULT_TX_PROBS, KF_PARTITION_PROBS, KF_UV_MODE_PROBS, KF_Y_MODE_PROBS,
    PARETO_TABLE, ROW_SCAN_4X4, ROW_SCAN_8X8, ROW_SCAN_16X16,
};
use crate::transform::{inv_1d_apply, inv_tx_2d};
use std::collections::VecDeque;

/// One encoded access unit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedPacket {
    /// Coded VP9 bytes (a single frame, no superframe index).
    pub data: Vec<u8>,
    /// Presentation timestamp (unused by the current caller; always None).
    pub pts: Option<i64>,
    /// True when the packet is a keyframe.
    pub keyframe: bool,
}

/// Encoder configuration; every field is optional and falls back to a
/// sensible default (qindex from `crf`/`q` when `qindex` is unset).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Vp9EncoderConfig {
    /// VP9 qindex directly (0..=255); 0 means lossless.
    pub qindex: Option<u32>,
    /// 0..=63 quality mapped onto the qindex (`crf * 4`, clamped off 0).
    pub crf: Option<u32>,
    /// Alias for a direct qindex (checked after `qindex` and `crf`).
    pub q: Option<u32>,
    /// Target bitrate in bits/sec; engages frame-level rate control.
    pub bitrate_bps: Option<f64>,
    /// Frame rate for the per-frame bit budget (default 30).
    pub fps: Option<f64>,
    /// Speed preset 0 (best) ..= 6 (fastest); values above 6 are clamped.
    /// Speeds >= 4 use a fixed split-to-8x8 partition instead of RD search.
    pub speed: Option<u32>,
    /// Maximum keyframe interval in frames. This encoder emits keyframes
    /// only (intra coding), so the interval only matters for API parity.
    pub keyframe_interval: Option<u32>,
    /// Accepted for API compatibility; ignored (no lookahead).
    pub lag: Option<u32>,
    /// Accepted for API compatibility; ignored.
    pub chain: Option<bool>,
}

/// VP9 encoder state.
#[derive(Debug, Default)]
pub struct Vp9Encoder {
    inner: Option<EncoderInner>,
}

impl Vp9Encoder {
    /// Create an unconfigured encoder; call [`Vp9Encoder::configure`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Apply configuration. Must be called before pushing frames.
    ///
    /// # Errors
    /// Currently infallible: configuration is stored as-is. The
    /// `Result` keeps the entry point symmetric with [`push_frame`](Self::push_frame).
    pub fn configure(&mut self, config: &Vp9EncoderConfig) -> Result<()> {
        self.inner = Some(EncoderInner::new(*config));
        Ok(())
    }

    /// Queue one tight 4:2:0 8-bit frame. `strides` are the row strides of
    /// the Y, U, V planes in bytes; `width`/`height` are luma dimensions.
    ///
    /// # Errors
    /// Returns [`Error::Invalid`] when the encoder is not configured
    /// or the frame dimensions are unsupported.
    pub fn push_frame(
        &mut self,
        planes: [&[u8]; 3],
        strides: [usize; 3],
        width: u32,
        height: u32,
    ) -> Result<()> {
        let inner = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::invalid("VP9 encoder is not configured"))?;
        inner.push_frame(planes, strides, width, height)
    }

    /// Take the next encoded packet: `Again` when the queue is empty,
    /// `Eof` after [`Vp9Encoder::flush`] once drained.
    ///
    /// # Errors
    /// Returns [`Error::Again`] when no packet is queued yet and
    /// [`Error::Eof`] once the encoder is flushed and drained.
    pub fn next_packet(&mut self) -> Result<EncodedPacket> {
        match self.inner.as_mut() {
            Some(inner) => inner.next_packet(),
            None => Err(Error::Again),
        }
    }

    /// Signal end of input.
    pub fn flush(&mut self) {
        if let Some(inner) = self.inner.as_mut() {
            inner.flush();
        }
    }
}

// ---------------------------------------------------------------------------
// Forward-transform matrices (numerical inverses of the spec inverse maps).

// Gaussian elimination index loop mirrors the textbook row walk.
#[allow(clippy::needless_range_loop)]
fn invert_matrix(mat: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = mat.len();
    let mut aug: Vec<Vec<f64>> = mat
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let mut r = row.clone();
            r.resize(2 * n, 0.0);
            r[n + i] = 1.0;
            r
        })
        .collect();
    for col in 0..n {
        // Partial pivot.
        let mut pivot = col;
        let mut best = aug[col][col].abs();
        for row in (col + 1)..n {
            if aug[row][col].abs() > best {
                best = aug[row][col].abs();
                pivot = row;
            }
        }
        if pivot != col {
            aug.swap(col, pivot);
        }
        let piv = aug[col][col];
        if piv == 0.0 {
            continue;
        }
        for slot in &mut aug[col] {
            *slot /= piv;
        }
        for row in 0..n {
            if row != col {
                let factor = aug[row][col];
                if factor != 0.0 {
                    let prow = aug[col].clone();
                    for (a, b) in aug[row].iter_mut().zip(prow.iter()) {
                        *a -= factor * b;
                    }
                }
            }
        }
    }
    aug.iter().map(|row| row[n..].to_vec()).collect()
}

fn inv_1d_matrix(n: u32, kind: u8) -> Vec<Vec<f64>> {
    let n0 = 1_usize << n;
    let scale: i64 = 1 << 20;
    let mut mat = vec![vec![0.0_f64; n0]; n0];
    for j in 0..n0 {
        let mut input = vec![0_i64; n0];
        input[j] = scale;
        let out = inv_1d_apply(&input, n, kind);
        for i in 0..n0 {
            mat[i][j] = f64::from(i32::try_from(out[i]).unwrap_or(0))
                / f64::from(i32::try_from(scale).unwrap_or(0));
        }
    }
    mat
}

/// Forward 1D matrices for one transform size/type: (`row_fwd`, `col_fwd`)
/// mapping residual samples to (unquantized) transform coefficients.
fn fwd_matrices(n: u32, tx_type: usize, lossless: bool) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    // kind codes for inv_1d_apply: 0 DCT, 1 ADST, 2 WHT shift2, 3 WHT shift0
    let (row_kind, col_kind) = if lossless {
        (2_u8, 3_u8)
    } else {
        match tx_type {
            TX_ADST_DCT => (0, 1),
            TX_DCT_ADST => (1, 0),
            TX_ADST_ADST => (1, 1),
            _ => (0, 0),
        }
    };
    let row_inv = inv_1d_matrix(n, row_kind);
    let col_inv = inv_1d_matrix(n, col_kind);
    // Decoder applies an extra Round2(v, min(6, n+2)) after columns; fold
    // that scale into the column inverse matrix so the forward is exact.
    let shift = (n + 2).min(6);
    let mut col_inv_scaled = col_inv;
    if !lossless {
        let s = f64::from(1_u32 << shift);
        for row in &mut col_inv_scaled {
            for v in row.iter_mut() {
                *v /= s;
            }
        }
    }
    (invert_matrix(&row_inv), invert_matrix(&col_inv_scaled))
}

fn apply_fwd(residual: &[i32], n0: usize, row_fwd: &[Vec<f64>], col_fwd: &[Vec<f64>]) -> Vec<f64> {
    // Forward = Row^{-1} after Col^{-1} (decoder applies rows then cols).
    let mut tmp = vec![0.0_f64; n0 * n0];
    for j in 0..n0 {
        for i in 0..n0 {
            let mut acc = 0.0_f64;
            for k in 0..n0 {
                acc += col_fwd[i][k] * f64::from(residual[k * n0 + j]);
            }
            tmp[i * n0 + j] = acc;
        }
    }
    let mut out = vec![0.0_f64; n0 * n0];
    for i in 0..n0 {
        for j in 0..n0 {
            let mut acc = 0.0_f64;
            for k in 0..n0 {
                acc += row_fwd[j][k] * tmp[i * n0 + k];
            }
            out[i * n0 + j] = acc;
        }
    }
    out
}

// ---------------------------------------------------------------------------

type FwdPair = (Vec<Vec<f64>>, Vec<Vec<f64>>);

/// Boolean-writer reserve budget in emitted-bit entries (one byte per bit
/// in the writer's backing store), scaled by mode-info count. Growth beyond
/// the reserve is fallible chunked reservation, never an abort.
fn writer_bit_budget(mi_count: usize) -> usize {
    mi_count.saturating_mul(64).saturating_add(4096)
}

/// Hard cap on boolean-writer entries (one byte per emitted bit). Per 8x8
/// mode-info block the coded bits are bounded by the coefficient count
/// (at most 96 coefficients at 4:2:0 in the finest partition) times the
/// widest level/mode coding, plus partition/mode overhead; 2048 bits per
/// mi covers that bound with headroom. Exceeding the cap is a codec error,
/// never unbounded growth, so `encoder_workspace_bytes` can charge it.
fn writer_bit_cap(mi_count: usize) -> usize {
    mi_count.saturating_mul(2048).saturating_add(4096)
}

/// Checked estimate of the encoder's peak working set for one frame of the
/// given dimensions at the given speed preset: source + reconstruction
/// padded `u16` planes, mode context vectors, boolean-writer caps, and the
/// packed output packet. Pipelines charge this against their memory budget
/// before admission instead of approximating the encoder workspace with a
/// fixed allowance.
///
/// Speeds >= 4 use the fast fixed partition path (no work cloning). RD
/// speeds (0..=3) clone the whole work state per partition candidate:
/// along the 64->32->16->8 recursion each level retains its parent work,
/// the best trial so far, and the candidate being evaluated, so up to 9
/// work copies (reconstruction planes + writer + contexts each; the source
/// planes are Arc-shared) can be live at once. The estimate charges that
/// bound for RD speeds.
#[must_use]
pub fn encoder_workspace_bytes(width: u32, height: u32, speed: u32) -> u64 {
    let mi_cols = u64::from(width).div_ceil(8);
    let mi_rows = u64::from(height).div_ceil(8);
    let mi_count = mi_cols.saturating_mul(mi_rows);
    let padded_w = mi_cols.saturating_mul(8);
    let padded_h = mi_rows.saturating_mul(8);
    // One padded FrameBuf: u16 planes total 3 bytes per luma sample.
    let frame_buf = padded_w.saturating_mul(padded_h).saturating_mul(3);
    let contexts = mi_count
        .saturating_mul(6)
        .saturating_add(mi_cols.saturating_mul(6))
        .saturating_add(mi_rows.saturating_mul(6))
        .saturating_add(mi_cols.div_ceil(8).saturating_mul(16))
        .saturating_add(mi_rows.div_ceil(8).saturating_mul(16));
    // Both boolean writers are hard-capped (see writer_bit_cap), but they
    // are not live at full capacity simultaneously: the compressed-header
    // writer finishes (packed to ~cap/8 bytes) before the tile writer
    // starts, and the tile writer's packed output adds another ~cap/8 at
    // finish. Peak writer memory is therefore ~1.25x one cap; charge 1.5x
    // for transient trial-clone slack.
    let writer_cap = mi_count.saturating_mul(2048).saturating_add(4096);
    if speed >= 4 {
        // Fast path: one source (Arc-shared) + one reconstruction buffer,
        // one live writer at ~1.25x cap peak (charged 1.5x), one contexts set.
        let writers = writer_cap.saturating_add(writer_cap / 2);
        frame_buf
            .saturating_mul(2)
            .saturating_add(contexts)
            .saturating_add(writers)
    } else {
        // RD path: shared source once + up to 9 cloned work copies
        // (reconstruction + writer cap + contexts each) + packed-output slack.
        let per_copy = frame_buf
            .saturating_add(writer_cap)
            .saturating_add(contexts);
        frame_buf
            .saturating_add(per_copy.saturating_mul(9))
            .saturating_add(writer_cap / 2)
    }
}

#[derive(Debug)]
struct EncoderInner {
    qindex: u32,
    bitrate_bps: Option<f64>,
    fps: f64,
    fast_partition: bool,
    queue: VecDeque<EncodedPacket>,
    flushed: bool,
    // Precomputed forward matrices indexed [tx_sz][tx_type] (+ lossless row).
    fwd: Vec<FwdPair>,
    fwd_lossless: Vec<FwdPair>,
}

impl EncoderInner {
    fn new(config: Vp9EncoderConfig) -> Self {
        let qindex = config
            .qindex
            .or_else(|| config.crf.map(|c| c.saturating_mul(4).clamp(1, 255)))
            .or(config.q)
            .unwrap_or(128)
            .min(255);
        let fps = config
            .fps
            .filter(|f| f.is_finite() && *f > 0.0)
            .unwrap_or(30.0);
        let speed = config.speed.unwrap_or(6).min(6);
        let mut fwd = Vec::with_capacity(16);
        let mut fwd_lossless = Vec::with_capacity(4);
        for tx_sz in 0..4_u32 {
            fwd_lossless.push(fwd_matrices(tx_sz + 2, 0, true));
            for tx_type in 0..4_usize {
                fwd.push(fwd_matrices(tx_sz + 2, tx_type, false));
            }
        }
        Self {
            qindex,
            bitrate_bps: config.bitrate_bps.filter(|b| b.is_finite() && *b > 0.0),
            fps,
            fast_partition: speed >= 4,
            queue: VecDeque::new(),
            flushed: false,
            fwd,
            fwd_lossless,
        }
    }

    // Packet byte counts are far below 2^53, so the f64 conversion is exact.
    #[allow(clippy::cast_precision_loss)]
    fn push_frame(
        &mut self,
        planes: [&[u8]; 3],
        strides: [usize; 3],
        width: u32,
        height: u32,
    ) -> Result<()> {
        let data = self.encode_frame(planes, strides, width, height)?;
        let bits = (data.len() as f64) * 8.0;
        if let Some(bitrate) = self.bitrate_bps {
            let target = bitrate / self.fps;
            if bits > target * 1.25 && self.qindex > 0 {
                self.qindex = (self.qindex + 4).min(255);
            } else if bits < target * 0.75 && self.qindex > 1 {
                self.qindex = self.qindex.saturating_sub(2).max(1);
            }
        }
        self.queue.push_back(EncodedPacket {
            data,
            pts: None,
            keyframe: true,
        });
        Ok(())
    }

    fn next_packet(&mut self) -> Result<EncodedPacket> {
        if let Some(packet) = self.queue.pop_front() {
            return Ok(packet);
        }
        Err(if self.flushed {
            Error::Eof
        } else {
            Error::Again
        })
    }

    fn flush(&mut self) {
        self.flushed = true;
    }

    // Frame encoding follows the spec tile/block order linearly.
    #[allow(clippy::too_many_lines)]
    fn encode_frame(
        &self,
        planes: [&[u8]; 3],
        strides: [usize; 3],
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>> {
        if width == 0 || height == 0 || width > MAX_DIMENSION || height > MAX_DIMENSION {
            return Err(Error::invalid("VP9 encode dimensions are out of range"));
        }
        // The emitted header signals the spec-minimum tile-column count and
        // the body is a single tile stream; above 4096 px that count is >1
        // and a decoder would expect size-prefixed per-tile streams.
        // Multi-tile emit is not implemented yet, so reject instead of
        // producing an undecodable stream.
        if width > 4096 {
            return Err(Error::invalid(
                "VP9 encode width above 4096 requires multi-tile output (not yet emitted)",
            ));
        }
        let pixels = u64::from(width).saturating_mul(u64::from(height));
        if pixels > MAX_PIXELS {
            return Err(Error::invalid("VP9 encode pixel count exceeds the cap"));
        }
        let cw = (usize::try_from(width).unwrap_or(0)).div_ceil(2);
        let ch = (usize::try_from(height).unwrap_or(0)).div_ceil(2);
        let dims = [
            (
                usize::try_from(width).unwrap_or(0),
                usize::try_from(height).unwrap_or(0),
            ),
            (cw, ch),
            (cw, ch),
        ];
        for (p, plane) in planes.iter().enumerate() {
            let (w, h) = dims[p];
            let stride = strides[p];
            if stride < w {
                return Err(Error::invalid("VP9 encode plane stride is too small"));
            }
            let need = stride.saturating_mul(h.saturating_sub(1)).saturating_add(w);
            if plane.len() < need {
                return Err(Error::invalid("VP9 encode plane is too small"));
            }
        }
        let mut src = FrameBuf::new(width, height, 8, 1, 1)?;
        for (p, plane) in planes.iter().enumerate() {
            let (w, h) = dims[p];
            let stride = strides[p];
            for y in 0..h {
                let row = plane
                    .get(y.saturating_mul(stride)..y.saturating_mul(stride).saturating_add(w))
                    .ok_or_else(|| Error::invalid("VP9 encode plane row out of bounds"))?;
                for (x, &v) in row.iter().enumerate() {
                    src.set_px(p, x, y, u16::from(v));
                }
            }
        }
        let recon = FrameBuf::new(width, height, 8, 1, 1)?;
        let mi_cols = ((usize::try_from(width).unwrap_or(0)) + 7) >> 3;
        let mi_rows = ((usize::try_from(height).unwrap_or(0)) + 7) >> 3;
        let mi_count = mi_cols.saturating_mul(mi_rows);
        let fallible = |n: usize, fill: u8| -> Result<Vec<u8>> {
            let mut v: Vec<u8> = Vec::new();
            v.try_reserve_exact(n)
                .map_err(|_| Error::invalid("VP9 encoder context allocation failed"))?;
            v.resize(n, fill);
            Ok(v)
        };
        let mut sub_modes_grid: Vec<[u8; 4]> = Vec::new();
        sub_modes_grid
            .try_reserve_exact(mi_count)
            .map_err(|_| Error::invalid("VP9 encoder context allocation failed"))?;
        sub_modes_grid.resize(mi_count, [u8::try_from(DC_PRED).unwrap_or(0); 4]);
        let work = EncWork {
            enc: BoolEncoder::with_capacity(writer_bit_budget(mi_count), writer_bit_cap(mi_count))?,
            recon,
            src: std::sync::Arc::new(src),
            above_nonzero: vec![fallible(mi_cols.saturating_mul(2), 0)?; 3],
            left_nonzero: vec![fallible(mi_rows.saturating_mul(2), 0)?; 3],
            above_partition: fallible(((mi_cols + 7) >> 3).saturating_mul(8), 0)?,
            left_partition: fallible(((mi_rows + 7) >> 3).saturating_mul(8), 0)?,
            sub_modes_grid,
            skips: fallible(mi_count, 0)?,
            tx_sizes: fallible(mi_count, 0)?,
            mi_cols,
            mi_rows,
            mi_col_start: 0,
            qindex: i32::try_from(self.qindex).unwrap_or(255),
            lossless: self.qindex == 0,
            tx_mode: if self.qindex == 0 {
                TX_MODE_ONLY_4X4
            } else {
                TX_MODE_SELECT
            },
            lambda: {
                let qdc = f64::from(DC_QLOOKUP[0][usize::try_from(self.qindex).unwrap_or(0)]);
                qdc * qdc / 512.0
            },
            fwd: &self.fwd,
            fwd_lossless: &self.fwd_lossless,
            fast_partition: self.fast_partition,
            coef: ProbGroup::defaults(),
            // Block state (set per block).
            mi_row: 0,
            mi_col: 0,
            mi_size: BLOCK_8X8,
            avail_u: false,
            avail_l: false,
        };
        let mut work = work;
        // Compressed header (bool-coded; probs are defaults and we write
        // no diff updates, matching the decoder's reset state).
        {
            let mut comp =
                BoolEncoder::with_capacity(writer_bit_budget(mi_count), writer_bit_cap(mi_count))?;
            if !work.lossless {
                comp.write_literal(2, u32::try_from(TX_MODE_ALLOW_32X32).unwrap_or(0));
                comp.write_literal(1, 1); // TX_MODE_SELECT
                for _ in 0..TX_SIZE_CONTEXTS_ENC {
                    for _ in 0..1 {
                        comp.write_bool(0, 252);
                    }
                    for _ in 0..2 {
                        comp.write_bool(0, 252);
                    }
                    for _ in 0..3 {
                        comp.write_bool(0, 252);
                    }
                }
            }
            let max_tx = TX_MODE_TO_BIGGEST[work.tx_mode];
            for _ in 0..=max_tx {
                comp.write_literal(1, 0);
            }
            for _ in 0..3 {
                comp.write_bool(0, 252);
            }
            let comp_bytes = comp.finish()?;
            // Tile data.
            work.enc =
                BoolEncoder::with_capacity(writer_bit_budget(mi_count), writer_bit_cap(mi_count))?;
            let mut r = 0_usize;
            while r < work.mi_rows {
                for row in &mut work.left_nonzero {
                    row.fill(0);
                }
                work.left_partition.fill(0);
                let mut c = 0_usize;
                while c < work.mi_cols {
                    // mi_col_start remains the tile start (0) across
                    // superblocks; resetting it per superblock would make
                    // encode_block treat intra-tile columns as tile edges.
                    let _ = work.encode_partition(r, c, BLOCK_64X64)?;
                    c += 8;
                }
                r += 8;
            }
            let tile_bytes = std::mem::take(&mut work.enc).finish()?;
            // Assemble frame.
            let mut bw = BitWriter::new();
            write_uncompressed_header(
                &mut bw,
                width,
                height,
                work.lf_level(),
                self.qindex,
                comp_bytes.len(),
            );
            let mut frame = bw.finish();
            let total_len = frame
                .len()
                .checked_add(comp_bytes.len())
                .and_then(|n| n.checked_add(tile_bytes.len()))
                .ok_or_else(|| Error::invalid("VP9 packet size overflow"))?;
            frame
                .try_reserve_exact(total_len - frame.len())
                .map_err(|_| Error::invalid("VP9 packet allocation failed"))?;
            frame.extend_from_slice(&comp_bytes);
            frame.extend_from_slice(&tile_bytes);
            Ok(frame)
        }
    }
}

const TX_SIZE_CONTEXTS_ENC: usize = 2;

impl EncWork<'_> {
    fn lf_level(&self) -> u32 {
        if self.lossless {
            0
        } else {
            (u32::try_from(self.qindex).unwrap_or(0) / 4).min(63)
        }
    }
}

/// MSB-first fixed-bit writer for the uncompressed header.
#[derive(Debug, Default)]
struct BitWriter {
    out: Vec<u8>,
    cur: u8,
    nbits: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self::default()
    }

    fn write_bit(&mut self, bit: u32) {
        self.cur = (self.cur << 1) | u8::try_from(bit & 1).unwrap_or(0);
        self.nbits += 1;
        if self.nbits == 8 {
            self.out.push(self.cur);
            self.cur = 0;
            self.nbits = 0;
        }
    }

    fn write_bits(&mut self, value: u32, n: u32) {
        for i in (0..n).rev() {
            self.write_bit((value >> i) & 1);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.nbits > 0 {
            self.cur <<= 8 - self.nbits;
            self.out.push(self.cur);
        }
        self.out
    }
}

fn calc_min_log2(sb64_cols: usize) -> u32 {
    let mut v = 0_u32;
    while (64_usize << v) < sb64_cols {
        v += 1;
    }
    v
}

fn calc_max_log2(sb64_cols: usize) -> u32 {
    let mut v = 1_u32;
    while (sb64_cols >> v) >= 4 {
        v += 1;
    }
    v.saturating_sub(1)
}

fn write_uncompressed_header(
    bw: &mut BitWriter,
    width: u32,
    height: u32,
    lf_level: u32,
    qindex: u32,
    header_size: usize,
) {
    bw.write_bits(2, 2); // frame_marker
    bw.write_bit(0); // profile_low
    bw.write_bit(0); // profile_high
    bw.write_bit(0); // show_existing_frame
    bw.write_bit(0); // frame_type = key
    bw.write_bit(1); // show_frame
    bw.write_bit(1); // error_resilient_mode
    for b in [0x49_u32, 0x83, 0x42] {
        bw.write_bits(b, 8);
    }
    bw.write_bits(0, 3); // color_space BT601
    bw.write_bit(0); // color_range limited
    bw.write_bits(width.saturating_sub(1), 16);
    bw.write_bits(height.saturating_sub(1), 16);
    bw.write_bit(0); // render_and_frame_size_different
    // error_resilient => refresh_frame_context/parallel defaults, no bits.
    bw.write_bits(0, 2); // frame_context_idx
    // loop_filter_params
    bw.write_bits(lf_level & 0x3F, 6);
    bw.write_bits(0, 3); // sharpness
    bw.write_bit(1); // delta_enabled
    bw.write_bit(0); // delta_update = 0
    // quantization_params (all deltas zero)
    bw.write_bits(qindex & 0xFF, 8);
    bw.write_bit(0);
    bw.write_bit(0);
    bw.write_bit(0);
    // segmentation_params: disabled
    bw.write_bit(0);
    // tile_info: single tile column group (minimum), zero tile rows
    let mi_cols = (usize::try_from(width).unwrap_or(0)).div_ceil(8);
    let sb64_cols = mi_cols.div_ceil(8);
    let min_log2 = calc_min_log2(sb64_cols);
    let max_log2 = calc_max_log2(sb64_cols);
    if min_log2 < max_log2 {
        bw.write_bit(0);
    }
    bw.write_bit(0); // tile_rows_log2 first bit
    bw.write_bits(u32::try_from(header_size).unwrap_or(u32::MAX), 16);
}

/// Working state for encoding one frame (mirrors the decoder's tile state).
// Encoder work flags mirror the spec frame-header state bits.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone)]
struct EncWork<'a> {
    enc: BoolEncoder,
    recon: FrameBuf,
    src: std::sync::Arc<FrameBuf>,
    above_nonzero: Vec<Vec<u8>>,
    left_nonzero: Vec<Vec<u8>>,
    above_partition: Vec<u8>,
    left_partition: Vec<u8>,
    sub_modes_grid: Vec<[u8; 4]>,
    skips: Vec<u8>,
    tx_sizes: Vec<u8>,
    mi_cols: usize,
    mi_rows: usize,
    mi_col_start: usize,
    qindex: i32,
    lossless: bool,
    tx_mode: usize,
    lambda: f64,
    fwd: &'a [FwdPair],
    fwd_lossless: &'a [FwdPair],
    fast_partition: bool,
    coef: ProbGroup,
    // Current block.
    mi_row: usize,
    mi_col: usize,
    mi_size: usize,
    avail_u: bool,
    avail_l: bool,
}

fn find_tree_path(tree: &[i32], target: i32) -> Vec<bool> {
    // Iterative DFS. The root (index 0) is always expanded first; reaching
    // a node <= 0 is a leaf with value -node.
    let mut stack: Vec<(i32, Vec<bool>)> = Vec::new();
    for bit in [true, false] {
        if let Some(&next) = tree.get(usize::from(bit)) {
            stack.push((next, vec![bit]));
        }
    }
    while let Some((node, path)) = stack.pop() {
        if node == -target {
            return path;
        }
        if node <= 0 {
            continue;
        }
        for bit in [true, false] {
            let idx = usize::try_from(node + i32::from(bit)).unwrap_or(usize::MAX);
            if let Some(&next) = tree.get(idx) {
                let mut p = path.clone();
                p.push(bit);
                stack.push((next, p));
            }
        }
    }
    Vec::new()
}

fn write_tree(enc: &mut BoolEncoder, tree: &[i32], target: i32, get_prob: &dyn Fn(usize) -> u8) {
    let path = find_tree_path(tree, target);
    let mut node: i32 = 0;
    for bit in path {
        let prob = get_prob(usize::try_from(node >> 1).unwrap_or(0));
        enc.write_bool(u32::from(bit), u32::from(prob));
        let idx = usize::try_from(node + i32::from(bit)).unwrap_or(0);
        node = tree.get(idx).copied().unwrap_or(-target);
        if node < 0 {
            break;
        }
    }
}

fn pareto_prob(node: usize, prob: u8) -> u8 {
    if node < 2 {
        return prob;
    }
    let x = (usize::from(prob) - 1) / 2;
    let hi = PARETO_TABLE[x][node - 2];
    if prob & 1 == 1 {
        hi
    } else {
        let hi2 = PARETO_TABLE[x + 1][node - 2];
        u8::try_from(u32::midpoint(u32::from(hi), u32::from(hi2))).unwrap_or(255)
    }
}

fn token_for_magnitude(mag: i32) -> usize {
    if mag == 0 {
        return 0;
    }
    let mut best = 0_usize;
    for (t, row) in EXTRA_BITS.iter().enumerate() {
        if mag >= i32::try_from(row[2]).unwrap_or(0) {
            best = t;
        }
    }
    best
}

impl EncWork<'_> {
    fn grid_idx(&self, r: usize, c: usize) -> usize {
        r.saturating_mul(self.mi_cols).saturating_add(c)
    }

    fn dc_quant(&self, plane: usize) -> i32 {
        let _ = plane;
        DC_QLOOKUP[0][usize::try_from(self.qindex.clamp(0, 255)).unwrap_or(0)]
    }

    fn ac_quant(&self, plane: usize) -> i32 {
        let _ = plane;
        AC_QLOOKUP[0][usize::try_from(self.qindex.clamp(0, 255)).unwrap_or(0)]
    }

    fn partition_ctx(&self, r: usize, c: usize, bsize: usize) -> usize {
        let num8x8 = NUM_8X8_W[bsize];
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
        bsl * 4 + left_bit * 2 + above_bit
    }

    fn write_partition_bits(
        &mut self,
        partition: usize,
        ctx: usize,
        has_rows: bool,
        has_cols: bool,
    ) {
        let probs = KF_PARTITION_PROBS[ctx];
        if has_rows && has_cols {
            // Both: full partition tree, node2 = node.
            let path = find_tree_path(&PARTITION_TREE, i32::try_from(partition).unwrap_or(0));
            let mut node: i32 = 0;
            for bit in path {
                self.enc.write_bool(
                    u32::from(bit),
                    u32::from(
                        probs
                            .get(usize::try_from(node >> 1).unwrap_or(0))
                            .copied()
                            .unwrap_or(128),
                    ),
                );
                let idx = usize::try_from(node + i32::from(bit)).unwrap_or(0);
                node = PARTITION_TREE.get(idx).copied().unwrap_or(-1);
                if node < 0 {
                    break;
                }
            }
        } else if has_cols {
            // cols tree {HORZ, SPLIT}: bit = partition==SPLIT
            self.enc
                .write_bool(u32::from(partition == PARTITION_SPLIT), u32::from(probs[1]));
        } else if has_rows {
            self.enc
                .write_bool(u32::from(partition == PARTITION_SPLIT), u32::from(probs[2]));
        }
        // Neither: forced SPLIT, no bits.
    }

    // Per-block SSE and bit counts are far below 2^53, so the f64 conversions are exact for mode costs.
    #[allow(clippy::cast_precision_loss)]
    fn encode_partition(&mut self, r: usize, c: usize, bsize: usize) -> Result<u64> {
        if r >= self.mi_rows || c >= self.mi_cols {
            return Ok(0);
        }
        let num8x8 = NUM_8X8_W[bsize];
        let half = num8x8 >> 1;
        let has_rows = r + half < self.mi_rows;
        let has_cols = c + half < self.mi_cols;
        let ctx = self.partition_ctx(r, c, bsize);
        // Candidate partitions consistent with the decoder's tree rules.
        let mut candidates: Vec<usize> = Vec::new();
        if bsize == BLOCK_8X8 {
            if has_rows || has_cols {
                candidates.push(PARTITION_NONE);
            } else {
                candidates.push(PARTITION_SPLIT);
            }
        } else if has_rows && has_cols {
            candidates = vec![
                PARTITION_NONE,
                PARTITION_HORZ,
                PARTITION_VERT,
                PARTITION_SPLIT,
            ];
        } else if has_cols {
            candidates = vec![PARTITION_HORZ, PARTITION_SPLIT];
        } else if has_rows {
            candidates = vec![PARTITION_VERT, PARTITION_SPLIT];
        } else {
            candidates = vec![PARTITION_SPLIT];
        }
        // Fast path: fixed SPLIT down to 8x8 (or forced cases).
        if self.fast_partition {
            let part = if bsize == BLOCK_8X8 {
                if has_rows || has_cols {
                    PARTITION_NONE
                } else {
                    PARTITION_SPLIT
                }
            } else {
                PARTITION_SPLIT
            };
            return self.encode_partition_choice(r, c, bsize, part, ctx, has_rows, has_cols, half);
        }
        let mut best: Option<(f64, EncWork<'_>, u64)> = None;
        for part in candidates {
            let subsize = SUBSIZE_LOOKUP[part][bsize];
            if subsize == BLOCK_INVALID {
                continue;
            }
            let mut trial = self.clone();
            trial.write_partition_bits(part, ctx, has_rows, has_cols);
            let sse = trial
                .encode_partition_children(r, c, bsize, part, subsize, has_rows, has_cols, half)?;
            trial.write_partition_context(r, c, bsize, part, subsize);
            let bits = trial.enc.bit_len().saturating_sub(self.enc.bit_len()) as f64;
            let cost = sse as f64 + self.lambda * bits;
            if best.as_ref().is_none_or(|(bc, _, _)| cost < *bc) {
                best = Some((cost, trial, sse));
            }
        }
        match best {
            Some((_, trial, sse)) => {
                *self = trial;
                Ok(sse)
            }
            None => Err(Error::invalid("VP9 encode has no valid partition")),
        }
    }

    // Partition search arguments mirror the spec §5.11.2 block-walk inputs.
    #[allow(clippy::too_many_arguments)]
    fn encode_partition_choice(
        &mut self,
        r: usize,
        c: usize,
        bsize: usize,
        part: usize,
        ctx: usize,
        has_rows: bool,
        has_cols: bool,
        half: usize,
    ) -> Result<u64> {
        let subsize = SUBSIZE_LOOKUP[part][bsize];
        if subsize == BLOCK_INVALID {
            return Err(Error::invalid("VP9 encode partition is invalid"));
        }
        self.write_partition_bits(part, ctx, has_rows, has_cols);
        let sse =
            self.encode_partition_children(r, c, bsize, part, subsize, has_rows, has_cols, half)?;
        self.write_partition_context(r, c, bsize, part, subsize);
        Ok(sse)
    }

    fn write_partition_context(
        &mut self,
        r: usize,
        c: usize,
        bsize: usize,
        part: usize,
        subsize: usize,
    ) {
        if bsize == BLOCK_8X8 || part != PARTITION_SPLIT {
            let num8x8 = NUM_8X8_W[bsize];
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
    }

    // Partition recursion arguments mirror the spec §5.11.2 block-walk inputs.
    #[allow(clippy::too_many_arguments)]
    fn encode_partition_children(
        &mut self,
        r: usize,
        c: usize,
        _bsize: usize,
        part: usize,
        subsize: usize,
        has_rows: bool,
        has_cols: bool,
        half: usize,
    ) -> Result<u64> {
        if subsize < BLOCK_8X8 || part == PARTITION_NONE {
            self.encode_block(r, c, subsize)
        } else if part == PARTITION_HORZ {
            let mut sse = self.encode_block(r, c, subsize)?;
            if has_rows {
                sse = sse.saturating_add(self.encode_block(r + half, c, subsize)?);
            }
            Ok(sse)
        } else if part == PARTITION_VERT {
            let mut sse = self.encode_block(r, c, subsize)?;
            if has_cols {
                sse = sse.saturating_add(self.encode_block(r, c + half, subsize)?);
            }
            Ok(sse)
        } else {
            let mut sse = self.encode_partition(r, c, subsize)?;
            sse = sse.saturating_add(self.encode_partition(r, c + half, subsize)?);
            sse = sse.saturating_add(self.encode_partition(r + half, c, subsize)?);
            sse = sse.saturating_add(self.encode_partition(r + half, c + half, subsize)?);
            Ok(sse)
        }
    }

    fn allowed_tx_sizes(&self, mi_size: usize) -> Vec<usize> {
        if self.lossless {
            return vec![TX_4X4];
        }
        let max_tx = MAX_TXSIZE_LOOKUP[mi_size].min(TX_MODE_TO_BIGGEST[self.tx_mode]);
        (0..=max_tx).collect()
    }

    fn kf_neighbor_modes(
        &self,
        major8: bool,
        idx: usize,
        idy: usize,
        sub_modes_cur: &[usize; 4],
    ) -> (usize, usize) {
        if major8 {
            let above = if self.avail_u {
                self.sub_modes_grid[self.grid_idx(self.mi_row.saturating_sub(1), self.mi_col)][2]
                    as usize
            } else {
                DC_PRED
            };
            let left = if self.avail_l {
                self.sub_modes_grid[self.grid_idx(self.mi_row, self.mi_col.saturating_sub(1))][1]
                    as usize
            } else {
                DC_PRED
            };
            (above, left)
        } else {
            let above = if idy != 0 {
                sub_modes_cur[idx]
            } else if self.avail_u {
                self.sub_modes_grid[self.grid_idx(self.mi_row.saturating_sub(1), self.mi_col)]
                    [2 + idx] as usize
            } else {
                DC_PRED
            };
            let left = if idx != 0 {
                sub_modes_cur[idy * 2]
            } else if self.avail_l {
                self.sub_modes_grid[self.grid_idx(self.mi_row, self.mi_col.saturating_sub(1))]
                    [1 + idy * 2] as usize
            } else {
                DC_PRED
            };
            (above, left)
        }
    }

    /// Save the recon pixels of the current block region (all planes).
    // Single-letter indices follow the spec block traversal.
    #[allow(clippy::many_single_char_names)]
    fn save_region(&self, r: usize, c: usize, subsize: usize) -> Vec<Vec<u16>> {
        let (bw, bh) = BLOCK_DIMS[subsize];
        let mut saved = Vec::with_capacity(3);
        for plane in 0..3 {
            let (sx, sy) = if plane > 0 { (1_u32, 1_u32) } else { (0, 0) };
            let bx = (c * 8) >> sx;
            let by = (r * 8) >> sy;
            let w = bw >> sx;
            let h = bh >> sy;
            let mut v = Vec::with_capacity(w.saturating_mul(h));
            for yy in 0..h {
                for xx in 0..w {
                    v.push(self.recon.px(plane, bx + xx, by + yy));
                }
            }
            saved.push(v);
        }
        saved
    }

    fn restore_region(&mut self, r: usize, c: usize, subsize: usize, saved: &[Vec<u16>]) {
        let (bw, bh) = BLOCK_DIMS[subsize];
        for (plane, vals) in saved.iter().enumerate() {
            let (sx, sy) = if plane > 0 { (1_u32, 1_u32) } else { (0, 0) };
            let bx = (c * 8) >> sx;
            let by = (r * 8) >> sy;
            let w = bw >> sx;
            let h = bh >> sy;
            let mut it = vals.iter();
            for yy in 0..h {
                for xx in 0..w {
                    if let Some(&v) = it.next() {
                        self.recon.set_px(plane, bx + xx, by + yy, v);
                    }
                }
            }
        }
    }

    /// Forward-transform + quantize one tx block. `recon` currently holds
    /// the prediction; returns raster-order tokens and applies the
    /// reconstruction into `recon`. Also returns SSE vs source.
    // The f64 coefficient is rounded before the cast, so the saturating cast is exact for bounded transform coefficients.
    #[allow(clippy::cast_possible_truncation)]
    fn process_tx_block(
        &mut self,
        plane: usize,
        start_x: usize,
        start_y: usize,
        tx_sz: usize,
        tx_type: usize,
    ) -> (Vec<i32>, u64) {
        let n = u32::try_from(tx_sz + 2).unwrap_or(0);
        let n0 = 1_usize << n;
        let dq_denom = if tx_sz == TX_32X32 { 2.0 } else { 1.0 };
        let dc_q = f64::from(self.dc_quant(plane));
        let ac_q = f64::from(self.ac_quant(plane));
        let mut residual = vec![0_i32; n0 * n0];
        for i in 0..n0 {
            for j in 0..n0 {
                let pred = i32::from(self.recon.px(plane, start_x + j, start_y + i));
                let src = i32::from(self.src.px(plane, start_x + j, start_y + i));
                residual[i * n0 + j] = src - pred;
            }
        }
        let mut tokens = vec![0_i32; n0 * n0];
        if self.lossless && tx_sz == TX_4X4 {
            // Exact integer forward WHT (inverse of the §8.7.1.10 butterfly
            // steps): the f64 matrix path rounds half-integer coefficients
            // and cannot reproduce the residual bit-exactly. Decoder
            // dequantizes token*4 (qindex 0 quants are 4); the row pass
            // prescale >>2 then yields the token matrix itself.
            fn fwd_wht1d(o: [i32; 4]) -> [i32; 4] {
                let a = o[0] + o[1];
                let d = o[3] - o[2];
                let e = (a - d) >> 1;
                let x1 = e - o[2];
                let x3 = e - o[1];
                [a - x1, x1, d + x3, x3]
            }
            let mut tmp = [[0_i32; 4]; 4];
            for j in 0..4 {
                let col = fwd_wht1d([
                    residual[j],
                    residual[4 + j],
                    residual[8 + j],
                    residual[12 + j],
                ]);
                for (i, v) in col.iter().enumerate() {
                    tmp[i][j] = *v;
                }
            }
            for (i, row) in tmp.iter().enumerate() {
                let t = fwd_wht1d(*row);
                tokens[i * 4..i * 4 + 4].copy_from_slice(&t);
            }
        } else {
            let (row_fwd, col_fwd) = if self.lossless {
                &self.fwd_lossless[tx_sz]
            } else {
                &self.fwd[tx_sz * 4 + tx_type]
            };
            let coeffs = apply_fwd(&residual, n0, row_fwd, col_fwd);
            for (idx, tok) in tokens.iter_mut().enumerate() {
                let q = if idx == 0 { dc_q } else { ac_q };
                let v = (coeffs[idx] * dq_denom / q).round();
                *tok = i32::try_from(v as i64).unwrap_or(0).clamp(-16450, 16450);
            }
        }
        // Reconstruct.
        let mut buf = vec![0_i64; n0 * n0];
        for (idx, tok) in tokens.iter().enumerate() {
            let q = if idx == 0 {
                i64::from(self.dc_quant(plane))
            } else {
                i64::from(self.ac_quant(plane))
            };
            let denom = if tx_sz == TX_32X32 { 2 } else { 1 };
            buf[idx] = i64::from(*tok) * q / denom;
        }
        inv_tx_2d(&mut buf, n, tx_type, self.lossless);
        let max_v = (1_i64 << self.recon.bit_depth) - 1;
        let mut sse: u64 = 0;
        for i in 0..n0 {
            for j in 0..n0 {
                let pred = i64::from(self.recon.px(plane, start_x + j, start_y + i));
                let v = (pred + buf[i * n0 + j]).clamp(0, max_v);
                self.recon.set_px(
                    plane,
                    start_x + j,
                    start_y + i,
                    u16::try_from(v).unwrap_or(u16::MAX),
                );
                let src = i64::from(self.src.px(plane, start_x + j, start_y + i));
                let d = v - src;
                sse = sse.saturating_add(u64::try_from(d * d).unwrap_or(u64::MAX));
            }
        }
        (tokens, sse)
    }

    fn scan_and_type(
        &self,
        plane: usize,
        tx_sz: usize,
        block_idx: usize,
        y_mode: usize,
        sub_modes: &[usize; 4],
    ) -> (&'static [u16], usize) {
        let tx_type = if plane > 0 || tx_sz == TX_32X32 {
            TX_DCT_DCT
        } else if tx_sz == TX_4X4 {
            if self.lossless {
                TX_DCT_DCT
            } else if self.mi_size >= BLOCK_8X8 {
                MODE2TXFM_MAP[y_mode]
            } else {
                MODE2TXFM_MAP[sub_modes[block_idx]]
            }
        } else {
            MODE2TXFM_MAP[y_mode]
        };
        let scan: &'static [u16] = match tx_sz {
            TX_4X4 => {
                if tx_type == TX_ADST_DCT {
                    &ROW_SCAN_4X4
                } else if tx_type == TX_DCT_ADST {
                    &COL_SCAN_4X4
                } else {
                    &DEFAULT_SCAN_4X4
                }
            }
            TX_8X8 => {
                if tx_type == TX_ADST_DCT {
                    &ROW_SCAN_8X8
                } else if tx_type == TX_DCT_ADST {
                    &COL_SCAN_8X8
                } else {
                    &DEFAULT_SCAN_8X8
                }
            }
            TX_16X16 => {
                if tx_type == TX_ADST_DCT {
                    &ROW_SCAN_16X16
                } else if tx_type == TX_DCT_ADST {
                    &COL_SCAN_16X16
                } else {
                    &DEFAULT_SCAN_16X16
                }
            }
            _ => &DEFAULT_SCAN_32X32,
        };
        (scan, tx_type)
    }

    // Argument list mirrors spec §8.4.13 context inputs; indices follow the spec traversal.
    #[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
    fn coef_context(
        &self,
        c: usize,
        pos: usize,
        plane: usize,
        tx_sz: usize,
        tx_type: usize,
        start_x: usize,
        start_y: usize,
        token_cache: &[usize; 1024],
    ) -> usize {
        if c == 0 {
            let (sx, sy) = if plane > 0 { (1_u32, 1_u32) } else { (0, 0) };
            let max_x = (2 * self.mi_cols) >> sx;
            let max_y = (2 * self.mi_rows) >> sy;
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
            (1 + token_cache[nb0] + token_cache[nb1]) >> 1
        }
    }

    /// Write one tx block's tokens (mirrors decoder `tokens()`).
    #[allow(clippy::too_many_arguments)]
    fn write_tokens(
        &mut self,
        plane: usize,
        start_x: usize,
        start_y: usize,
        tx_sz: usize,
        tx_type: usize,
        tokens: &[i32],
        y_mode: usize,
        sub_modes: &[usize; 4],
        block_idx: usize,
    ) -> bool {
        let (scan, _) = self.scan_and_type(plane, tx_sz, block_idx, y_mode, sub_modes);
        let seg_eob = 16_usize << (tx_sz << 1);
        let plane_flag = usize::from(plane > 0);
        let mut token_cache = [0_usize; 1024];
        let mut check_eob = true;
        let mut c = 0_usize;
        let mut nonzero = false;
        while c < seg_eob {
            let pos = usize::from(scan[c]);
            let band = if tx_sz == TX_4X4 {
                usize::from(COEFBAND_4X4[c])
            } else {
                usize::from(COEFBAND_8X8PLUS[c])
            };
            let ctx = self.coef_context(
                c,
                pos,
                plane,
                tx_sz,
                tx_type,
                start_x,
                start_y,
                &token_cache,
            );
            let coef = tokens[pos];
            let token = token_for_magnitude(i32::try_from(coef.unsigned_abs()).unwrap_or(0));
            if check_eob {
                let prob = self.coef.coef[tx_sz][plane_flag][0][band][ctx][0];
                let more = (c..seg_eob).any(|k| tokens[usize::from(scan[k])] != 0);
                self.enc.write_bool(u32::from(more), u32::from(prob));
                if !more {
                    break;
                }
            }
            let base = self.coef.coef[tx_sz][plane_flag][0][band][ctx];
            // token tree walk
            let path = find_tree_path(&TOKEN_TREE, i32::try_from(token).unwrap_or(0));
            let mut node: i32 = 0;
            for bit in path {
                let idx = (usize::try_from(node >> 1).unwrap_or(0) + 1).min(2);
                let prob = pareto_prob(usize::try_from(node >> 1).unwrap_or(0), base[idx]);
                self.enc.write_bool(u32::from(bit), u32::from(prob));
                let nidx = usize::try_from(node + i32::from(bit)).unwrap_or(0);
                node = TOKEN_TREE.get(nidx).copied().unwrap_or(-1);
                if node < 0 {
                    break;
                }
            }
            token_cache[pos] = ENERGY_CLASS[token];
            if token == 0 {
                check_eob = false;
            } else {
                nonzero = true;
                let cat = usize::try_from(EXTRA_BITS[token][0]).unwrap_or(0);
                let num_extra = EXTRA_BITS[token][1];
                let base_v = i32::try_from(EXTRA_BITS[token][2]).unwrap_or(0);
                let extra = (i32::try_from(coef.unsigned_abs()).unwrap_or(0) - base_v).max(0);
                for e in 0..num_extra {
                    let bit = (extra >> (num_extra - 1 - e)) & 1;
                    self.enc.write_bool(
                        u32::try_from(bit).unwrap_or(0),
                        CAT_PROBS[cat][usize::try_from(e).unwrap_or(0)],
                    );
                }
                self.enc.write_literal(1, u32::from(coef < 0));
                check_eob = true;
            }
            c += 1;
        }
        // Decoder's nonzero flag: loop executed at least one iteration
        // (first more_coefs read was 1), regardless of token values.
        let _ = nonzero;
        c > 0
    }

    /// Residual commit for one block with chosen modes. When `write_bits`
    /// is true, token bits are written; recon is always updated.
    #[allow(clippy::too_many_arguments)]
    fn residual_block(
        &mut self,
        y_mode: usize,
        uv_mode: usize,
        sub_modes: &[usize; 4],
        tx_size: usize,
        skip: bool,
        write_bits: bool,
    ) -> u64 {
        let bsize = if self.mi_size < BLOCK_8X8 {
            BLOCK_8X8
        } else {
            self.mi_size
        };
        let mut total_sse: u64 = 0;
        for plane in 0..3 {
            let tx_sz = if plane > 0 {
                uv_tx_size(self.mi_size, tx_size, 1, 1)
            } else {
                tx_size
            };
            let step = 1_usize << tx_sz;
            let (sub_x, sub_y) = if plane > 0 { (1_u32, 1_u32) } else { (0, 0) };
            let plane_sz = plane_block_size(bsize, sub_x, sub_y);
            let num4_width = NUM_4X4_W[plane_sz];
            let num4_height = NUM_4X4_H[plane_sz];
            let base_x = (self.mi_col * 8) >> sub_x;
            let base_y = (self.mi_row * 8) >> sub_y;
            let max_x = (self.mi_cols * 8) >> sub_x;
            let max_y = (self.mi_rows * 8) >> sub_y;
            let mut block_idx = 0_usize;
            let mut yy = 0_usize;
            while yy < num4_height {
                let mut xx = 0_usize;
                while xx < num4_width {
                    let start_x = base_x + 4 * xx;
                    let start_y = base_y + 4 * yy;
                    let mut nonzero = false;
                    if start_x < max_x && start_y < max_y {
                        let mode = if plane > 0 {
                            uv_mode
                        } else if self.mi_size >= BLOCK_8X8 {
                            y_mode
                        } else {
                            sub_modes[block_idx]
                        };
                        predict_intra(
                            &mut self.recon,
                            plane,
                            start_x,
                            start_y,
                            self.avail_l || xx > 0,
                            self.avail_u || yy > 0,
                            xx + step < num4_width,
                            tx_sz,
                            mode,
                            self.mi_cols,
                            self.mi_rows,
                        );
                        if skip {
                            // Prediction only: recon already holds pred from
                            // predict_intra above; accumulate pred-only SSE.
                            let n0 = 1_usize << (tx_sz + 2);
                            for i in 0..n0 {
                                for j in 0..n0 {
                                    let pred =
                                        i64::from(self.recon.px(plane, start_x + j, start_y + i));
                                    let srcv =
                                        i64::from(self.src.px(plane, start_x + j, start_y + i));
                                    let d = pred - srcv;
                                    total_sse = total_sse
                                        .saturating_add(u64::try_from(d * d).unwrap_or(u64::MAX));
                                }
                            }
                            nonzero = false;
                        } else {
                            let (_, tx_type) =
                                self.scan_and_type(plane, tx_sz, block_idx, y_mode, sub_modes);
                            let (tokens, sse) =
                                self.process_tx_block(plane, start_x, start_y, tx_sz, tx_type);
                            total_sse = total_sse.saturating_add(sse);
                            if write_bits {
                                nonzero = self.write_tokens(
                                    plane, start_x, start_y, tx_sz, tx_type, &tokens, y_mode,
                                    sub_modes, block_idx,
                                );
                            } else {
                                nonzero = tokens.iter().any(|&v| v != 0);
                            }
                        }
                    }
                    if write_bits {
                        for i in 0..step {
                            if let Some(slot) =
                                self.above_nonzero[plane].get_mut((start_x >> 2) + i)
                            {
                                *slot = u8::from(nonzero);
                            }
                            if let Some(slot) = self.left_nonzero[plane].get_mut((start_y >> 2) + i)
                            {
                                *slot = u8::from(nonzero);
                            }
                        }
                    }
                    block_idx += 1;
                    xx += step;
                }
                yy += step;
            }
        }
        total_sse
    }

    fn encode_block(&mut self, r: usize, c: usize, subsize: usize) -> Result<u64> {
        self.mi_row = r;
        self.mi_col = c;
        self.mi_size = subsize;
        self.mi_col_start = self.mi_col_start.min(c);
        self.avail_u = r > 0;
        self.avail_l = c > self.mi_col_start;
        if subsize >= BLOCK_8X8 {
            self.encode_block_major(r, c, subsize)
        } else {
            self.encode_block_minor(r, c, subsize)
        }
    }

    fn encode_block_major(&mut self, r: usize, c: usize, subsize: usize) -> Result<u64> {
        // Search (y_mode, tx, uv_mode) by SSE with save/restore of the region.
        let saved = self.save_region(r, c, subsize);
        let mut best: Option<(u64, usize, usize, usize, bool)> = None;
        for y_mode in 0..10_usize {
            for &tx in &self.allowed_tx_sizes(subsize) {
                for &uv_mode in &[DC_PRED, V_PRED, H_PRED, TM_PRED] {
                    let sub_modes = [y_mode; 4];
                    let sse = self.residual_block(y_mode, uv_mode, &sub_modes, tx, false, false);
                    let all_zero = {
                        // tokens all zero iff recon == pred everywhere: check via
                        // re-derivation is expensive; use SSE-independent flag:
                        // residual_block applied recon; all-zero iff sse equals
                        // pred-only error. Instead track via a sentinel: recompute
                        // quickly by checking if any token would be nonzero is
                        // complex; use sse==pred_sse computed on the fly below.
                        false
                    };
                    let _ = all_zero;
                    if best.as_ref().is_none_or(|(bs, _, _, _, _)| sse < *bs) {
                        best = Some((sse, y_mode, tx, uv_mode, false));
                    }
                    self.restore_region(r, c, subsize, &saved);
                }
            }
        }
        let (sse, y_mode, tx, uv_mode, _) =
            best.ok_or_else(|| Error::invalid("VP9 encode search failed"))?;
        // Determine skip: all-zero tokens iff residual pred-only equals best recon.
        // Compute by re-running residual and comparing recon to pred-only pass.
        // Cheaper: run residual commit with skip=false, then check if any token
        // was nonzero via write_tokens' return aggregation.
        // We do mode-info bits first, then residual with write_bits.
        // Skip decision: trial-run residual_block on a clone-free basis:
        // (process_tx_block already applied; tokens were all zero iff the SSE
        // equals the pred-only SSE). Compute pred-only SSE by restoring and
        // running predict-only residual (skip=true path recomputes pred).
        let saved2 = self.save_region(r, c, subsize);
        let _ = self.residual_block(y_mode, uv_mode, &[y_mode; 4], tx, true, false);
        let pred_sse = self.block_sse(r, c, subsize);
        self.restore_region(r, c, subsize, &saved2);
        let skip = pred_sse == sse;
        // Write mode-info bits.
        self.write_skip_bit(skip);
        self.write_tx_size(subsize, tx);
        self.write_y_mode_kf(y_mode, &[y_mode; 4]);
        self.write_uv_mode_kf(y_mode, uv_mode);
        let sub_modes = [y_mode; 4];
        let committed_sse = self.residual_block(y_mode, uv_mode, &sub_modes, tx, skip, true);
        let _ = committed_sse;
        // Update grids.
        let bw = NUM_8X8_W[subsize];
        let bh = NUM_8X8_H[subsize];
        for yy in 0..bh {
            for xx in 0..bw {
                let gi = self.grid_idx(r + yy, c + xx);
                if gi < self.skips.len() {
                    self.skips[gi] = u8::from(skip);
                    self.tx_sizes[gi] = u8::try_from(tx).unwrap_or(0);
                    self.sub_modes_grid[gi] = [u8::try_from(y_mode).unwrap_or(0); 4];
                }
            }
        }
        Ok(sse)
    }

    // Single-letter block indices follow the spec traversal.
    #[allow(clippy::many_single_char_names)]
    fn block_sse(&self, r: usize, c: usize, subsize: usize) -> u64 {
        let (bw, bh) = BLOCK_DIMS[subsize];
        let mut sse: u64 = 0;
        for plane in 0..3 {
            let (sx, sy) = if plane > 0 { (1_u32, 1_u32) } else { (0, 0) };
            let bx = (c * 8) >> sx;
            let by = (r * 8) >> sy;
            let w = bw >> sx;
            let h = bh >> sy;
            for yy in 0..h {
                for xx in 0..w {
                    let d = i64::from(self.recon.px(plane, bx + xx, by + yy))
                        - i64::from(self.src.px(plane, bx + xx, by + yy));
                    sse = sse.saturating_add(u64::try_from(d * d).unwrap_or(u64::MAX));
                }
            }
        }
        sse
    }

    fn encode_block_minor(&mut self, r: usize, c: usize, subsize: usize) -> Result<u64> {
        // subsize < 8x8 (only 4x4 from forced SPLIT at 8x8): per-group modes.
        // Snapshot the whole mi region (luma 8x8 + chroma 4x4s) at entry so
        // the commit pass can re-run cleanly after the search.
        let entry_saved = self.save_region(r, c, BLOCK_8X8);
        let num4_width = NUM_4X4_W[subsize];
        let num4_height = NUM_4X4_H[subsize];
        let mut sub_modes = [DC_PRED; 4];
        let mut group_modes: Vec<(usize, usize, usize)> = Vec::new();
        let mut total_sse: u64 = 0;
        let mut any_nonzero = false;
        let mut idy = 0_usize;
        while idy < 2 {
            let mut idx = 0_usize;
            while idx < 2 {
                let saved = self.save_minor_group_region(r, c, subsize, idy, idx);
                let mut best: Option<(u64, usize)> = None;
                for mode in 0..10_usize {
                    let mut trial_modes = sub_modes;
                    for y2 in 0..num4_height {
                        for x2 in 0..num4_width {
                            trial_modes[(idy + y2) * 2 + idx + x2] = mode;
                        }
                    }
                    let (sse, _) = self.eval_minor_group(r, c, subsize, idy, idx, trial_modes);
                    if best.as_ref().is_none_or(|(bs, _)| sse < *bs) {
                        best = Some((sse, mode));
                    }
                    self.restore_minor_group_region(r, c, subsize, idy, idx, &saved);
                }
                let (gsse, mode) =
                    best.ok_or_else(|| Error::invalid("VP9 encode minor search failed"))?;
                total_sse = total_sse.saturating_add(gsse);
                for y2 in 0..num4_height {
                    for x2 in 0..num4_width {
                        sub_modes[(idy + y2) * 2 + idx + x2] = mode;
                    }
                }
                group_modes.push((idy, idx, mode));
                let (_, nz) = self.eval_minor_group(r, c, subsize, idy, idx, sub_modes);
                any_nonzero |= nz;
                idx += num4_width;
            }
            idy += num4_height;
        }
        let y_mode = sub_modes[3].min(9);
        let (uv_mode, uv_nz) = self.search_uv_minor(r, c, subsize, y_mode, &sub_modes)?;
        any_nonzero |= uv_nz;
        let skip = !any_nonzero;
        // Restore entry state, write mode bits, then commit residual.
        self.restore_region(r, c, BLOCK_8X8, &entry_saved);
        self.write_skip_bit(skip);
        for &(g_idy, g_idx, mode) in &group_modes {
            let (above, left) = self.kf_neighbor_modes(false, g_idx, g_idy, &sub_modes);
            let probs = KF_Y_MODE_PROBS[above.min(9)][left.min(9)];
            write_tree(
                &mut self.enc,
                &INTRA_MODE_TREE,
                i32::try_from(mode).unwrap_or(0),
                &|node| probs.get(node).copied().unwrap_or(128),
            );
        }
        self.write_uv_mode_kf(y_mode, uv_mode);
        let committed = self.residual_block(y_mode, uv_mode, &sub_modes, TX_4X4, skip, true);
        let _ = committed;
        let gi = self.grid_idx(r, c);
        if gi < self.skips.len() {
            self.skips[gi] = u8::from(skip);
            self.tx_sizes[gi] = u8::try_from(TX_4X4).unwrap_or(0);
            self.sub_modes_grid[gi] = [
                u8::try_from(sub_modes[0]).unwrap_or(0),
                u8::try_from(sub_modes[1]).unwrap_or(0),
                u8::try_from(sub_modes[2]).unwrap_or(0),
                u8::try_from(sub_modes[3]).unwrap_or(0),
            ];
        }
        Ok(total_sse)
    }

    fn save_minor_group_region(
        &self,
        r: usize,
        c: usize,
        subsize: usize,
        idy: usize,
        idx: usize,
    ) -> Vec<u16> {
        let num4_width = NUM_4X4_W[subsize];
        let num4_height = NUM_4X4_H[subsize];
        let mut v = Vec::new();
        for y2 in 0..num4_height {
            for x2 in 0..num4_width {
                let bx = c * 8 + (idx + x2) * 4;
                let by = r * 8 + (idy + y2) * 4;
                for yy in 0..4 {
                    for xx in 0..4 {
                        v.push(self.recon.px(0, bx + xx, by + yy));
                    }
                }
            }
        }
        v
    }

    fn restore_minor_group_region(
        &mut self,
        r: usize,
        c: usize,
        subsize: usize,
        idy: usize,
        idx: usize,
        saved: &[u16],
    ) {
        let num4_width = NUM_4X4_W[subsize];
        let num4_height = NUM_4X4_H[subsize];
        let mut it = saved.iter();
        for y2 in 0..num4_height {
            for x2 in 0..num4_width {
                let bx = c * 8 + (idx + x2) * 4;
                let by = r * 8 + (idy + y2) * 4;
                for yy in 0..4 {
                    for xx in 0..4 {
                        if let Some(&v) = it.next() {
                            self.recon.set_px(0, bx + xx, by + yy, v);
                        }
                    }
                }
            }
        }
    }

    fn eval_minor_group(
        &mut self,
        r: usize,
        c: usize,
        subsize: usize,
        idy: usize,
        idx: usize,
        sub_modes: [usize; 4],
    ) -> (u64, bool) {
        let num4_width = NUM_4X4_W[subsize];
        let num4_height = NUM_4X4_H[subsize];
        let mut sse: u64 = 0;
        let mut any_nz = false;
        for y2 in 0..num4_height {
            for x2 in 0..num4_width {
                let gx = idx + x2;
                let gy = idy + y2;
                let start_x = c * 8 + gx * 4;
                let start_y = r * 8 + gy * 4;
                let mode = sub_modes[gy * 2 + gx];
                predict_intra(
                    &mut self.recon,
                    0,
                    start_x,
                    start_y,
                    self.avail_l || gx > 0,
                    self.avail_u || gy > 0,
                    gx + 1 < 2,
                    TX_4X4,
                    mode,
                    self.mi_cols,
                    self.mi_rows,
                );
                let (_, tx_type) = self.scan_and_type(0, TX_4X4, gy * 2 + gx, mode, &sub_modes);
                let (tokens, gsse) = self.process_tx_block(0, start_x, start_y, TX_4X4, tx_type);
                any_nz |= tokens.iter().any(|&v| v != 0);
                sse = sse.saturating_add(gsse);
            }
        }
        (sse, any_nz)
    }

    fn search_uv_minor(
        &mut self,
        r: usize,
        c: usize,
        _subsize: usize,
        _y_mode: usize,
        _sub_modes: &[usize; 4],
    ) -> Result<(usize, bool)> {
        // Chroma for minor blocks: single 4x4 tx per plane at mi origin.
        let saved: Vec<Vec<u16>> = (1..3)
            .map(|plane| {
                let mut v = Vec::new();
                for yy in 0..4 {
                    for xx in 0..4 {
                        v.push(self.recon.px(plane, c * 4 + xx, r * 4 + yy));
                    }
                }
                v
            })
            .collect();
        let mut best: Option<(u64, usize)> = None;
        for &uv_mode in &[DC_PRED, V_PRED, H_PRED, TM_PRED] {
            let mut sse: u64 = 0;
            for plane in 1..3 {
                predict_intra(
                    &mut self.recon,
                    plane,
                    c * 4,
                    r * 4,
                    self.avail_l,
                    self.avail_u,
                    c + 1 < self.mi_cols,
                    TX_4X4,
                    uv_mode,
                    self.mi_cols,
                    self.mi_rows,
                );
                let (_t, gsse) = self.process_tx_block(plane, c * 4, r * 4, TX_4X4, TX_DCT_DCT);
                sse = sse.saturating_add(gsse);
            }
            if best.as_ref().is_none_or(|(bs, _)| sse < *bs) {
                best = Some((sse, uv_mode));
            }
            for (pi, plane) in (1..3).enumerate() {
                let mut it = saved[pi].iter();
                for yy in 0..4 {
                    for xx in 0..4 {
                        if let Some(&v) = it.next() {
                            self.recon.set_px(plane, c * 4 + xx, r * 4 + yy, v);
                        }
                    }
                }
                let _ = plane;
            }
        }
        let (_, uv_mode) = best.ok_or_else(|| Error::invalid("VP9 encode uv search failed"))?;
        // Apply chosen uv mode.
        let mut any_nz = false;
        for plane in 1..3 {
            predict_intra(
                &mut self.recon,
                plane,
                c * 4,
                r * 4,
                self.avail_l,
                self.avail_u,
                c + 1 < self.mi_cols,
                TX_4X4,
                uv_mode,
                self.mi_cols,
                self.mi_rows,
            );
            let (tokens, _) = self.process_tx_block(plane, c * 4, r * 4, TX_4X4, TX_DCT_DCT);
            any_nz |= tokens.iter().any(|&v| v != 0);
        }
        Ok((uv_mode, any_nz))
    }

    fn write_skip_bit(&mut self, skip: bool) {
        let mut ctx = 0_usize;
        if self.avail_u {
            ctx +=
                usize::from(self.skips[self.grid_idx(self.mi_row.saturating_sub(1), self.mi_col)]);
        }
        if self.avail_l {
            ctx +=
                usize::from(self.skips[self.grid_idx(self.mi_row, self.mi_col.saturating_sub(1))]);
        }
        self.enc
            .write_bool(u32::from(skip), u32::from(DEFAULT_SKIP_PROB[ctx]));
    }

    fn write_tx_size(&mut self, _mi_size: usize, tx: usize) {
        if self.tx_mode != TX_MODE_SELECT || self.mi_size < BLOCK_8X8 {
            return;
        }
        let max_tx = MAX_TXSIZE_LOOKUP[self.mi_size];
        let mut above = max_tx;
        if self.avail_u
            && self.skips[self.grid_idx(self.mi_row.saturating_sub(1), self.mi_col)] == 0
        {
            above = usize::from(
                self.tx_sizes[self.grid_idx(self.mi_row.saturating_sub(1), self.mi_col)],
            );
        }
        let mut left = max_tx;
        if self.avail_l
            && self.skips[self.grid_idx(self.mi_row, self.mi_col.saturating_sub(1))] == 0
        {
            left = usize::from(
                self.tx_sizes[self.grid_idx(self.mi_row, self.mi_col.saturating_sub(1))],
            );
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
        let probs = DEFAULT_TX_PROBS[max_tx][ctx];
        write_tree(
            &mut self.enc,
            tree,
            i32::try_from(tx).unwrap_or(0),
            &|node| probs.get(node).copied().unwrap_or(128),
        );
    }

    fn write_y_mode_kf(&mut self, y_mode: usize, sub_modes: &[usize; 4]) {
        let (above, left) = self.kf_neighbor_modes(true, 0, 0, sub_modes);
        let probs = KF_Y_MODE_PROBS[above.min(9)][left.min(9)];
        write_tree(
            &mut self.enc,
            &INTRA_MODE_TREE,
            i32::try_from(y_mode).unwrap_or(0),
            &|node| probs.get(node).copied().unwrap_or(128),
        );
    }

    fn write_uv_mode_kf(&mut self, y_mode: usize, uv_mode: usize) {
        let probs = KF_UV_MODE_PROBS[y_mode.min(9)];
        write_tree(
            &mut self.enc,
            &INTRA_MODE_TREE,
            i32::try_from(uv_mode).unwrap_or(0),
            &|node| probs.get(node).copied().unwrap_or(128),
        );
    }
}
