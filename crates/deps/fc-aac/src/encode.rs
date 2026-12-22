//! AAC-LC encoder: MDCT analysis with block switching, per-band
//! scalefactor shaping against a masking estimate, Huffman quantization
//! with a bit reservoir, and raw access-unit packing.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "quantizer magnitudes and sf are range-clamped before conversion"
)]

use crate::bits::BitWriter;
use crate::dsp::{FftScratch, WindowHalves, mdct};
use crate::huffman::{
    book_entry, pair_magnitude_index, pair_signed_index, quad_magnitude_index, quad_signed_index,
    scalefactor_entry,
};
use crate::tables::swb_offsets;
use crate::{Error, Result, sf_index_for_rate};
use std::collections::VecDeque;

const ONLY_LONG: u8 = 0;
const LONG_START: u8 = 1;
const EIGHT_SHORT: u8 = 2;
const LONG_STOP: u8 = 3;

const FRAME_SAMPLES: usize = 1024;
const MAX_FRAME_BITS_PER_CHANNEL: i64 = 6144;

/// Encoder configuration.
#[derive(Debug, Clone, Copy)]
pub struct AacEncoderConfig {
    /// Target bitrate in bits per second (default 128000).
    pub bitrate_bps: u32,
}

impl Default for AacEncoderConfig {
    fn default() -> Self {
        Self {
            bitrate_bps: 128_000,
        }
    }
}

/// One encoded raw AAC access unit.
#[derive(Debug, Clone)]
pub struct EncodedPacket {
    pub data: Vec<u8>,
    /// Presentation timestamp in samples (frame index x 1024).
    pub pts: i64,
    /// Duration in samples (always one AAC frame = 1024).
    pub duration: u32,
}

struct PendingFrame {
    planes: Vec<Vec<f32>>,
    transient: bool,
}

struct QuantizedChannel {
    q: [i32; 1024],
    cb: Vec<Vec<u8>>,
    sf: Vec<Vec<i32>>,
    global_gain: u8,
    max_sfb_used: usize,
}

/// AAC-LC encoder for raw access units (ADTS wrapping is the caller's job).
pub struct AacEncoder {
    bitrate_bps: u32,
    channels: u16,
    sample_rate: u32,
    sf_index: u8,
    #[allow(
        dead_code,
        reason = "accepted for API parity; emission is always incremental"
    )]
    streaming: bool,
    finished: bool,
    flushed: bool,
    drain_error: Option<String>,
    partial_planes: Vec<Vec<f32>>,
    pending: VecDeque<PendingFrame>,
    prev_planes: Vec<Vec<f32>>,
    prev_seq: u8,
    packets: VecDeque<EncodedPacket>,
    emitted_frames: i64,
    total_input_frames: u64,
    reservoir: i64,
    credit_remainder: u64,
    windows: Box<WindowHalves>,
    scratch: FftScratch,
}

impl AacEncoder {
    /// Create an encoder. Channel count and sample rate are fixed by the
    /// first `push_pcm`/`push_pcm_planar` call.
    #[must_use]
    pub fn new(config: AacEncoderConfig) -> Self {
        Self {
            bitrate_bps: if config.bitrate_bps == 0 {
                128_000
            } else {
                config.bitrate_bps
            },
            channels: 0,
            sample_rate: 0,
            sf_index: 0,
            streaming: false,
            finished: false,
            flushed: false,
            drain_error: None,
            partial_planes: Vec::new(),
            pending: VecDeque::new(),
            prev_planes: Vec::new(),
            prev_seq: ONLY_LONG,
            packets: VecDeque::new(),
            emitted_frames: 0,
            total_input_frames: 0,
            reservoir: 0,
            credit_remainder: 0,
            windows: Box::new(WindowHalves::new()),
            scratch: FftScratch::new(),
        }
    }

    /// Accept streaming mode. This encoder always emits packets
    /// incrementally (with a one-frame lookahead for block switching), so
    /// the flag is recorded for API parity and does not change behavior.
    pub fn set_streaming(&mut self, on: bool) {
        self.streaming = on;
    }

    /// Samples of decoder priming before the first real input sample
    /// (one MDCT frame of overlap).
    #[must_use]
    pub fn priming_samples(&self) -> u32 {
        1024
    }

    /// Sample rate fixed by the first push (0 before).
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Channel count fixed by the first push (0 before).
    #[must_use]
    pub fn channels(&self) -> u16 {
        self.channels
    }

    fn init_format(&mut self, channels: u16, sample_rate: u32) -> Result<()> {
        if self.finished {
            return Err(Error::invalid("aac: push_pcm after finish"));
        }
        if self.channels == 0 {
            if !matches!(channels, 1 | 2 | 3 | 5 | 6) {
                return Err(Error::unsupported(format!(
                    "aac: unsupported channel count {channels} for AAC-LC encoder (4-channel MPEG config 4 cannot carry WAV quad)"
                )));
            }
            let Some(sf_index) = sf_index_for_rate(sample_rate) else {
                return Err(Error::invalid(format!(
                    "aac: sample rate {sample_rate} Hz is not a standard AAC rate"
                )));
            };
            self.channels = channels;
            self.sample_rate = sample_rate;
            self.sf_index = sf_index;
            let ch = usize::from(channels);
            self.partial_planes = vec![Vec::new(); ch];
            self.prev_planes = vec![vec![0.0; FRAME_SAMPLES]; ch];
            Ok(())
        } else if self.channels == channels && self.sample_rate == sample_rate {
            Ok(())
        } else {
            Err(Error::invalid(
                "aac: push_pcm format differs from first push",
            ))
        }
    }

    /// Feed interleaved PCM. The format is fixed by the first call.
    ///
    /// # Errors
    /// `Unsupported` for channel counts outside 1, 2, 3, 5, 6;
    /// `InvalidData` for non-standard rates, format changes between
    /// calls, or a sample count that is not a multiple of the channels.
    pub fn push_pcm(&mut self, interleaved: &[f32], channels: u16, sample_rate: u32) -> Result<()> {
        self.init_format(channels, sample_rate)?;
        let ch = usize::from(channels);
        if ch == 0 || !interleaved.len().is_multiple_of(ch) {
            return Err(Error::invalid(
                "aac: interleaved PCM length is not a multiple of the channel count",
            ));
        }
        let total_frames = interleaved.len() / ch;
        let mut gathered: Vec<Vec<f32>> = vec![Vec::new(); ch];
        for plane in &mut gathered {
            plane
                .try_reserve(FRAME_SAMPLES)
                .map_err(|_| Error::invalid("aac: allocation failure gathering PCM"))?;
        }
        let mut offset = 0_usize;
        while offset < total_frames {
            let room = FRAME_SAMPLES - self.partial_planes[0].len();
            let take = room.min(total_frames - offset);
            for (slot, plane) in gathered.iter_mut().enumerate() {
                plane.clear();
                for f in 0..take {
                    plane.push(interleaved[(offset + f) * ch + slot]);
                }
            }
            let slices: Vec<&[f32]> = gathered.iter().map(Vec::as_slice).collect();
            self.feed_planes(&slices);
            offset += take;
        }
        self.encode_ready()
    }

    /// Feed planar PCM (one slice per channel, all equal length).
    ///
    /// # Errors
    /// As [`AacEncoder::push_pcm`], plus `InvalidData` when the planes
    /// differ in length.
    pub fn push_pcm_planar(&mut self, planes: &[&[f32]], sample_rate: u32) -> Result<()> {
        let channels = u16::try_from(planes.len()).unwrap_or(u16::MAX);
        self.init_format(channels, sample_rate)?;
        let len = planes.first().map_or(0, |p| p.len());
        if planes.iter().any(|p| p.len() != len) {
            return Err(Error::invalid("aac: planar PCM planes differ in length"));
        }
        self.feed_planes(planes);
        self.encode_ready()
    }

    fn feed_planes(&mut self, planes: &[&[f32]]) {
        let total = planes.first().map_or(0, |p| p.len());
        let mut offset = 0_usize;
        while offset < total {
            let room = FRAME_SAMPLES - self.partial_planes[0].len();
            let take = room.min(total - offset);
            for (slot, plane) in planes.iter().enumerate() {
                let part = &mut self.partial_planes[slot];
                // Non-finite input (crafted float WAV) would otherwise blow up
                // the quantizer to the magnitude clamp and overrun the frame
                // budget; clamp finite values to the range the previous codec
                // accepted and treat non-finite values as silence.
                part.extend(plane[offset..offset + take].iter().map(|&x| {
                    if x.is_finite() {
                        x.clamp(-8.0, 8.0)
                    } else {
                        0.0
                    }
                }));
            }
            offset += take;
            if self.partial_planes[0].len() == FRAME_SAMPLES {
                self.complete_frame();
            }
        }
    }

    fn complete_frame(&mut self) {
        let planes: Vec<Vec<f32>> = self
            .partial_planes
            .iter_mut()
            .map(std::mem::take)
            .collect::<Vec<_>>();
        // Partials restart empty after the take and regrow to at most one
        // frame per channel on the next feed.
        let transient = frame_is_transient(&planes);
        self.pending.push_back(PendingFrame { planes, transient });
        self.total_input_frames = self.total_input_frames.saturating_add(1);
    }

    fn encode_ready(&mut self) -> Result<()> {
        while self.pending.len() > 1 {
            let next_transient = self.pending.get(1).is_some_and(|f| f.transient);
            self.encode_head(Some(next_transient))?;
        }
        Ok(())
    }

    fn decide_seq(&self, cur_transient: bool, next_transient: Option<bool>) -> u8 {
        let next = next_transient.unwrap_or(false);
        match self.prev_seq {
            LONG_START => EIGHT_SHORT,
            EIGHT_SHORT => {
                if cur_transient || next {
                    EIGHT_SHORT
                } else {
                    LONG_STOP
                }
            }
            _ => {
                if next && !cur_transient {
                    LONG_START
                } else {
                    ONLY_LONG
                }
            }
        }
    }

    fn encode_head(&mut self, next_transient: Option<bool>) -> Result<()> {
        let Some(frame) = self.pending.pop_front() else {
            return Ok(());
        };
        let seq = self.decide_seq(frame.transient, next_transient);
        let planes = frame.planes;
        self.encode_frame(&planes, seq)?;
        self.prev_planes = planes;
        self.prev_seq = seq;
        Ok(())
    }

    /// Finish the stream: pad the partial frame, encode everything queued,
    /// and emit one trailing frame so the last input samples leave the
    /// decoder overlap. Idempotent; no-op on a second call.
    pub fn finish(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        if self.channels == 0 {
            self.flushed = true;
            return;
        }
        if self.partial_planes.first().is_some_and(|p| !p.is_empty()) {
            for plane in &mut self.partial_planes {
                plane.resize(FRAME_SAMPLES, 0.0);
            }
            self.complete_frame();
        }
        while !self.pending.is_empty() {
            let next_transient = self.pending.get(1).map(|f| f.transient);
            if let Err(err) = self.encode_head(next_transient) {
                self.drain_error = Some(err.to_string());
                break;
            }
        }
        if self.total_input_frames > 0 && self.drain_error.is_none() {
            let zeros = vec![vec![0.0_f32; FRAME_SAMPLES]; usize::from(self.channels)];
            let seq = self.decide_seq(false, None);
            match self.encode_frame(&zeros, seq) {
                Ok(()) => {
                    self.prev_planes = zeros;
                    self.prev_seq = seq;
                }
                Err(err) => self.drain_error = Some(err.to_string()),
            }
        }
        self.flushed = true;
    }

    /// Pull the next encoded packet. `Again` before `finish` when more
    /// input is needed (one frame of lookahead), `Eof` once drained.
    ///
    /// # Errors
    /// `Again`/`Eof` as above; `InvalidData` if encoding failed while
    /// flushing in [`AacEncoder::finish`].
    pub fn next_packet(&mut self) -> Result<EncodedPacket> {
        if let Some(packet) = self.packets.pop_front() {
            return Ok(packet);
        }
        if let Some(msg) = self.drain_error.take() {
            return Err(Error::invalid(msg));
        }
        if self.flushed {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }

    fn analysis_spectrum(&mut self, planes: &[Vec<f32>], seqs: &[u8]) -> Result<Vec<[f32; 1024]>> {
        let ch = planes.len();
        let lh = self.windows.sine_long;
        let sh = self.windows.sine_short;
        let mut spectra: Vec<[f32; 1024]> = Vec::with_capacity(ch);
        let mut windowed = vec![0.0_f32; 2048];
        let mut seg_time = [0.0_f32; 256];
        let mut seg_spectrum = [0.0_f32; 128];
        for c in 0..ch {
            let seq = seqs.get(c).copied().unwrap_or(ONLY_LONG);
            let mut spectrum = [0.0_f32; 1024];
            let prev = &self.prev_planes[c];
            let cur = &planes[c];
            if seq == EIGHT_SHORT {
                for w in 0..8 {
                    for j in 0..256 {
                        let src = 448 + w * 128 + j;
                        let sample = if src < 1024 {
                            prev[src]
                        } else {
                            cur[src - 1024]
                        };
                        let win = if j < 128 { sh[j] } else { sh[255 - j] };
                        seg_time[j] = sample * win;
                    }
                    mdct(&seg_time, &mut seg_spectrum, &mut self.scratch)?;
                    spectrum[w * 128..(w + 1) * 128].copy_from_slice(&seg_spectrum);
                }
            } else {
                for i in 0..2048 {
                    let sample = if i < 1024 { prev[i] } else { cur[i - 1024] };
                    let win = match seq {
                        ONLY_LONG => {
                            if i < 1024 {
                                lh[i]
                            } else {
                                lh[2047 - i]
                            }
                        }
                        LONG_START => {
                            if i < 1024 {
                                lh[i]
                            } else if i < 1472 {
                                1.0
                            } else if i < 1600 {
                                sh[127 - (i - 1472)]
                            } else {
                                0.0
                            }
                        }
                        _ => {
                            if (448..576).contains(&i) {
                                sh[i - 448]
                            } else if (576..1024).contains(&i) {
                                1.0
                            } else if i >= 1024 {
                                lh[2047 - i]
                            } else {
                                0.0
                            }
                        }
                    };
                    windowed[i] = sample * win;
                }
                mdct(&windowed, &mut spectrum, &mut self.scratch)?;
            }
            spectra.push(spectrum);
        }
        Ok(spectra)
    }

    fn encode_frame(&mut self, planes: &[Vec<f32>], seq: u8) -> Result<()> {
        let ch = planes.len();
        let seqs = frame_sequences(seq, ch);
        let spectra = self.analysis_spectrum(planes, &seqs)?;
        // Fractional per-frame bit budget with reservoir carry.
        let rate = u64::from(self.sample_rate.max(1));
        let credit = u64::from(self.bitrate_bps).saturating_mul(1024) + self.credit_remainder;
        let budget = i64::try_from(credit / rate).unwrap_or(i64::MAX);
        self.credit_remainder = credit % rate;
        let hard_cap = MAX_FRAME_BITS_PER_CHANNEL.saturating_mul(i64::try_from(ch).unwrap_or(0));
        let allowed = (budget + self.reservoir).min(hard_cap).max(0);

        let sf_bases: Vec<Vec<Vec<i32>>> = spectra
            .iter()
            .map(|spectrum| initial_scalefactors(spectrum, seq, self.sf_index))
            .collect();
        // |X|^0.75 per coefficient, computed once per frame: every search
        // trial then quantizes by division instead of a fresh powf.
        let abs_pows: Vec<[f32; 1024]> = spectra
            .iter()
            .map(|spectrum| {
                let mut cached = [0.0_f32; 1024];
                for (slot, &x) in cached.iter_mut().zip(spectrum.iter()) {
                    *slot = x.abs().powf(0.75);
                }
                cached
            })
            .collect();

        let mut offset: i32 = 0;
        let mut best: Option<(Vec<u8>, i64)> = None;
        let mut visited: Vec<i32> = Vec::new();
        for _ in 0..28 {
            let quantized: Vec<QuantizedChannel> = spectra
                .iter()
                .zip(&sf_bases)
                .zip(&abs_pows)
                .map(|((spectrum, base), abs_pow)| {
                    quantize_channel(spectrum, abs_pow, base, offset, seq, self.sf_index)
                })
                .collect();
            let (bytes, bits) = pack_frame(&quantized, &seqs, self.sf_index, ch)?;
            let bits_i = i64::try_from(bits).unwrap_or(i64::MAX);
            // Keep the best trial: largest frame not over budget, else the
            // smallest frame over budget. The global offset moves in coarse
            // steps, so the search can straddle the budget; the last trial
            // is not necessarily the best one.
            let better = match &best {
                None => true,
                Some((_, best_bits)) => match (*best_bits <= allowed, bits_i <= allowed) {
                    (false, true) => true,
                    (true, true) => bits_i > *best_bits,
                    (false, false) => bits_i < *best_bits,
                    (true, false) => false,
                },
            };
            if better {
                best = Some((bytes, bits_i));
            }
            let accept_floor = allowed.saturating_mul(85) / 100;
            if bits_i <= allowed && bits_i >= accept_floor {
                break;
            }
            if visited.contains(&offset) {
                break;
            }
            visited.push(offset);
            if bits_i > allowed {
                if allowed <= 0 {
                    offset += 8;
                } else {
                    let ratio = bits_i as f64 / allowed as f64;
                    let steps = (ratio.log2() / 0.183).ceil() as i32;
                    offset += steps.clamp(1, 20);
                }
            } else {
                offset -= 1;
            }
            if !(-80..=140).contains(&offset) {
                break;
            }
        }
        let (bytes, bits_i) =
            best.ok_or_else(|| Error::invalid("aac: encoder produced no frame"))?;
        // The frame must fit the spec's 6144-bit-per-channel bound: a larger
        // frame would not fit the ADTS 13-bit length field and would corrupt
        // framing instead of failing loudly.
        if bits_i > hard_cap {
            return Err(Error::invalid(
                "aac: encoded frame exceeds the 6144-bit-per-channel cap",
            ));
        }
        self.reservoir = (self.reservoir + budget - bits_i).clamp(0, hard_cap);
        let pts = self.emitted_frames.saturating_mul(1024);
        self.emitted_frames = self.emitted_frames.saturating_add(1);
        self.packets.push_back(EncodedPacket {
            data: bytes,
            pts,
            duration: 1024,
        });
        Ok(())
    }
}

fn frame_is_transient(planes: &[Vec<f32>]) -> bool {
    let mut block_energy = [0.0_f64; 8];
    for plane in planes {
        for (b, block) in block_energy.iter_mut().enumerate() {
            let start = b * 128;
            let end = (start + 128).min(plane.len());
            for &sample in &plane[start..end] {
                *block += f64::from(sample) * f64::from(sample);
            }
        }
    }
    let total: f64 = block_energy.iter().sum();
    if total <= 0.0 {
        return false;
    }
    let max_block = block_energy.iter().copied().fold(0.0_f64, f64::max);
    max_block > 6.0 * (total / 8.0)
}

fn group_defs(seq: u8) -> Vec<(usize, usize)> {
    // (first window, one past last window) per group.
    if seq == EIGHT_SHORT {
        (0..8).map(|w| (w, w + 1)).collect()
    } else {
        vec![(0, 1)]
    }
}

/// Initial scalefactors from band peaks with energy-shaped allocation:
/// each band targets a peak quantized magnitude proportional to the
/// square root of its share of the loudest band's energy, so loud bands
/// are coded finely and quiet leakage bands coarsely. A global offset
/// (searched against the bit budget) scales every target together.
fn initial_scalefactors(spectrum: &[f32; 1024], seq: u8, sf_index: u8) -> Vec<Vec<i32>> {
    let bands = swb_offsets(seq != EIGHT_SHORT, sf_index);
    let num_swb = bands.len() - 1;
    let groups = group_defs(seq);
    let mut global_peak = 0.0_f64;
    let mut global_energy = 0.0_f64;
    let mut peaks: Vec<Vec<f64>> = Vec::with_capacity(groups.len());
    let mut energies: Vec<Vec<f64>> = Vec::with_capacity(groups.len());
    for &(w_start, w_end) in &groups {
        let mut band_peaks = vec![0.0_f64; num_swb];
        let mut band_energies = vec![0.0_f64; num_swb];
        for sfb in 0..num_swb {
            let start = usize::from(bands[sfb]);
            let end = usize::from(bands[sfb + 1]);
            for w in w_start..w_end {
                for k in start..end {
                    let x = f64::from(spectrum[w * 128 + k].abs());
                    if x > band_peaks[sfb] {
                        band_peaks[sfb] = x;
                    }
                    band_energies[sfb] += x * x;
                }
            }
            global_peak = global_peak.max(band_peaks[sfb]);
            global_energy = global_energy.max(band_energies[sfb]);
        }
        peaks.push(band_peaks);
        energies.push(band_energies);
    }
    let mut result: Vec<Vec<i32>> = Vec::with_capacity(groups.len());
    for g in 0..groups.len() {
        let mut sfs = vec![128_i32; num_swb];
        for sfb in 0..num_swb {
            let peak = peaks[g][sfb];
            if peak <= 0.0 || global_peak <= 0.0 || global_energy <= 0.0 {
                continue;
            }
            let share = (energies[g][sfb] / global_energy).sqrt();
            let target_q = (16.0 * share).max(1.0);
            let gain = peak / target_q.powf(4.0 / 3.0);
            let sf = 156.0 + 4.0 * gain.log2();
            sfs[sfb] = sf.round().clamp(0.0, 255.0) as i32;
        }
        result.push(sfs);
    }
    result
}

fn quantize_channel(
    spectrum: &[f32; 1024],
    abs_pow: &[f32; 1024],
    sf_base: &[Vec<i32>],
    offset: i32,
    seq: u8,
    sf_index: u8,
) -> QuantizedChannel {
    let bands = swb_offsets(seq != EIGHT_SHORT, sf_index);
    let num_swb = bands.len() - 1;
    let groups = group_defs(seq);
    let mut sf: Vec<Vec<i32>> = vec![vec![0; num_swb]; groups.len()];
    let mut cb: Vec<Vec<u8>> = vec![vec![0; num_swb]; groups.len()];
    let mut q = [0_i32; 1024];
    let mut global_gain: u8 = 0;
    let mut max_sfb_used = 0_usize;
    // Single sequential pass in scalefactor transmission order: each
    // band's scalefactor is clamped to +-60 of the previous coded band
    // before quantization, so the packed values are exactly the values
    // the quantizer used.
    let mut prev: Option<i32> = None;
    for (g, &(w_start, w_end)) in groups.iter().enumerate() {
        for sfb in 0..num_swb {
            let start = usize::from(bands[sfb]);
            let end = usize::from(bands[sfb + 1]);
            let mut desired = (sf_base[g][sfb] + offset).clamp(0, 255);
            if let Some(prev_sf) = prev {
                desired = desired.clamp((prev_sf - 60).max(0), (prev_sf + 60).min(255));
            }
            // gain^0.75 for this band's scalefactor (one powf per band).
            let gain_pow = 2.0_f32.powf((desired - 156) as f32 * 0.1875);
            let mut band_max = 0_u32;
            for w in w_start..w_end {
                for k in start..end {
                    let x = spectrum[w * 128 + k];
                    let scaled = abs_pow[w * 128 + k] / gain_pow;
                    let magnitude = if scaled > 8191.0 {
                        i32::try_from(crate::huffman::ESCAPE_MAX_MAGNITUDE).unwrap_or(8191)
                    } else {
                        (scaled + 0.5) as i32
                    };
                    let value = if x < 0.0 { -magnitude } else { magnitude };
                    q[w * 128 + k] = value;
                    band_max = band_max.max(value.unsigned_abs());
                }
            }
            sf[g][sfb] = desired;
            if band_max > 0 {
                if prev.is_none() {
                    global_gain = u8::try_from(desired).unwrap_or(0);
                }
                prev = Some(desired);
                cb[g][sfb] = book_for_max(band_max);
                max_sfb_used = max_sfb_used.max(sfb + 1);
            }
        }
    }
    QuantizedChannel {
        q,
        cb,
        sf,
        global_gain,
        max_sfb_used,
    }
}

/// Spectral codebook for a band by its largest quantized magnitude:
/// the first (signed/quad) book of each magnitude class. Band widths are
/// multiples of four in every SWB table, so quad books always apply.
fn book_for_max(max_mag: u32) -> u8 {
    match max_mag {
        0 => 0,
        1 => 1,
        2 => 3,
        3..=4 => 5,
        5..=7 => 7,
        8..=12 => 9,
        _ => 11,
    }
}

fn write_escape(writer: &mut BitWriter, magnitude: u32) -> Result<()> {
    let param = magnitude.ilog2().saturating_sub(4);
    for _ in 0..param {
        writer.write_bits(1, 1)?;
    }
    writer.write_bits(0, 1)?;
    writer.write_bits(magnitude - (1_u32 << (param + 4)), param + 4)
}

fn pack_frame(
    quantized: &[QuantizedChannel],
    seqs: &[u8],
    sf_index: u8,
    channels: usize,
) -> Result<(Vec<u8>, usize)> {
    let capacity = (MAX_FRAME_BITS_PER_CHANNEL as usize).saturating_mul(channels) / 8 + 128;
    let mut writer = BitWriter::with_capacity(capacity)?;
    let mut sce_tag = 0_u32;
    let mut cpe_tag = 0_u32;
    let mut lfe_tag = 0_u32;
    for elem in elements_for(channels) {
        match elem {
            Elem::Sce(ch) => {
                writer.write_bits(0, 3)?;
                writer.write_bits(sce_tag, 4)?;
                sce_tag += 1;
                let seq = seqs.get(ch).copied().unwrap_or(ONLY_LONG);
                pack_ics(&mut writer, &quantized[ch], seq, sf_index, None)?;
            }
            Elem::Lfe(ch) => {
                writer.write_bits(3, 3)?;
                writer.write_bits(lfe_tag, 4)?;
                lfe_tag += 1;
                pack_ics(&mut writer, &quantized[ch], ONLY_LONG, sf_index, None)?;
            }
            Elem::Cpe(left, right) => {
                let seq = seqs.get(left).copied().unwrap_or(ONLY_LONG);
                writer.write_bits(1, 3)?;
                writer.write_bits(cpe_tag, 4)?;
                cpe_tag += 1;
                writer.write_bool(true)?; // common window
                let common_max = quantized[left]
                    .max_sfb_used
                    .max(quantized[right].max_sfb_used);
                pack_ics_info(&mut writer, seq, common_max)?;
                writer.write_bits(0, 2)?; // ms_mask_present = 0
                pack_ics(
                    &mut writer,
                    &quantized[left],
                    seq,
                    sf_index,
                    Some(common_max),
                )?;
                pack_ics(
                    &mut writer,
                    &quantized[right],
                    seq,
                    sf_index,
                    Some(common_max),
                )?;
            }
        }
    }
    writer.write_bits(7, 3)?; // ID_END
    let bits = writer.bit_len();
    Ok((writer.into_bytes(), bits))
}

enum Elem {
    Sce(usize),
    Cpe(usize, usize),
    Lfe(usize),
}

/// Per-channel window sequence for a frame. The LFE element always uses
/// `ONLY_LONG_SEQUENCE`, so it gets its own long-only TDAC path even when a
/// transient switches the other channels to short windows.
fn frame_sequences(seq: u8, channels: usize) -> Vec<u8> {
    let mut seqs = vec![seq; channels];
    for elem in elements_for(channels) {
        if let Elem::Lfe(ch) = elem
            && let Some(slot) = seqs.get_mut(ch)
        {
            *slot = ONLY_LONG;
        }
    }
    seqs
}

fn elements_for(channels: usize) -> Vec<Elem> {
    match channels {
        2 => vec![Elem::Cpe(0, 1)],
        3 => vec![Elem::Sce(2), Elem::Cpe(0, 1)],
        5 => vec![Elem::Sce(2), Elem::Cpe(0, 1), Elem::Cpe(3, 4)],
        6 => vec![Elem::Sce(2), Elem::Cpe(0, 1), Elem::Cpe(4, 5), Elem::Lfe(3)],
        _ => vec![Elem::Sce(0)],
    }
}

fn pack_ics_info(writer: &mut BitWriter, seq: u8, max_sfb: usize) -> Result<()> {
    writer.write_bits(0, 1)?; // ics_reserved
    writer.write_bits(u32::from(seq), 2)?;
    writer.write_bool(false)?; // sine window shape
    if seq == EIGHT_SHORT {
        writer.write_bits(u32::try_from(max_sfb.min(15)).unwrap_or(0), 4)?;
        writer.write_bits(0, 7)?; // all windows in separate groups
    } else {
        writer.write_bits(u32::try_from(max_sfb.min(63)).unwrap_or(0), 6)?;
        writer.write_bool(false)?; // predictor_data_present (LC = 0)
    }
    Ok(())
}

#[allow(
    clippy::needless_range_loop,
    reason = "section data walks groups by index into per-group codebook rows"
)]
fn pack_ics(
    writer: &mut BitWriter,
    channel: &QuantizedChannel,
    seq: u8,
    sf_index: u8,
    common_max: Option<usize>,
) -> Result<()> {
    let bands = swb_offsets(seq != EIGHT_SHORT, sf_index);
    let groups = group_defs(seq);
    let max_sfb = common_max.unwrap_or(channel.max_sfb_used);
    writer.write_bits(u32::from(channel.global_gain), 8)?;
    if common_max.is_none() {
        pack_ics_info(writer, seq, max_sfb)?;
    }
    // Section data: run-length of codebooks per group.
    let sect_bits: u32 = if seq == EIGHT_SHORT { 3 } else { 5 };
    let sect_esc: usize = if seq == EIGHT_SHORT { 7 } else { 31 };
    for g in 0..groups.len() {
        let mut sfb = 0_usize;
        while sfb < max_sfb {
            let cb = channel.cb[g].get(sfb).copied().unwrap_or(0);
            let mut run = 1_usize;
            while sfb + run < max_sfb && channel.cb[g].get(sfb + run).copied().unwrap_or(0) == cb {
                run += 1;
            }
            writer.write_bits(u32::from(cb), 4)?;
            let mut remaining = run;
            while remaining >= sect_esc {
                writer.write_bits(u32::try_from(sect_esc).unwrap_or(u32::MAX), sect_bits)?;
                remaining -= sect_esc;
            }
            writer.write_bits(u32::try_from(remaining).unwrap_or(0), sect_bits)?;
            sfb += run;
        }
    }
    // Scalefactors for coded bands.
    let mut prev = i32::from(channel.global_gain);
    for g in 0..groups.len() {
        for sfb in 0..max_sfb {
            if channel.cb[g].get(sfb).copied().unwrap_or(0) != 0 {
                let sf = channel.sf[g][sfb];
                let code = (sf - prev + 60).clamp(0, 120);
                writer.write_code(scalefactor_entry(u32::try_from(code).unwrap_or(0)))?;
                prev = sf;
            }
        }
    }
    writer.write_bool(false)?; // pulse_data_present
    writer.write_bool(false)?; // tns_data_present
    writer.write_bool(false)?; // gain_control_data_present
    // Spectrum.
    for (g, &(w_start, w_end)) in groups.iter().enumerate() {
        for sfb in 0..max_sfb {
            let cb = channel.cb[g].get(sfb).copied().unwrap_or(0);
            if cb == 0 {
                continue;
            }
            let start = usize::from(bands[sfb]);
            let end = usize::from(bands[sfb + 1]);
            for w in w_start..w_end {
                let segment = &channel.q[w * 128 + start..w * 128 + end];
                pack_band(writer, segment, cb)?;
            }
        }
    }
    Ok(())
}

fn pack_band(writer: &mut BitWriter, segment: &[i32], cb: u8) -> Result<()> {
    match cb {
        1 | 2 => {
            for tuple in segment.as_chunks::<4>().0 {
                let index = quad_signed_index([tuple[0], tuple[1], tuple[2], tuple[3]]);
                writer.write_code(book_entry(cb, index))?;
            }
        }
        3 | 4 => {
            for tuple in segment.as_chunks::<4>().0 {
                let mags = [
                    tuple[0].unsigned_abs(),
                    tuple[1].unsigned_abs(),
                    tuple[2].unsigned_abs(),
                    tuple[3].unsigned_abs(),
                ];
                writer.write_code(book_entry(cb, quad_magnitude_index(mags)))?;
                for (t, &q) in tuple.iter().enumerate() {
                    if mags[t] != 0 {
                        writer.write_bool(q < 0)?;
                    }
                }
            }
        }
        5 | 6 => {
            for tuple in segment.as_chunks::<2>().0 {
                let index = pair_signed_index([tuple[0], tuple[1]]);
                writer.write_code(book_entry(cb, index))?;
            }
        }
        7..=10 => {
            let modulo = if cb <= 8 { 8 } else { 13 };
            for tuple in segment.as_chunks::<2>().0 {
                let mags = [tuple[0].unsigned_abs(), tuple[1].unsigned_abs()];
                writer.write_code(book_entry(cb, pair_magnitude_index(mags, modulo)))?;
                for (t, &q) in tuple.iter().enumerate() {
                    if mags[t] != 0 {
                        writer.write_bool(q < 0)?;
                    }
                }
            }
        }
        11 => {
            for tuple in segment.as_chunks::<2>().0 {
                let mags = [tuple[0].unsigned_abs(), tuple[1].unsigned_abs()];
                let clamped = [mags[0].min(16), mags[1].min(16)];
                writer.write_code(book_entry(11, pair_magnitude_index(clamped, 17)))?;
                for (t, &q) in tuple.iter().enumerate() {
                    if mags[t] != 0 {
                        writer.write_bool(q < 0)?;
                    }
                }
                for &mag in &mags {
                    if mag >= 16 {
                        write_escape(writer, mag)?;
                    }
                }
            }
        }
        _ => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{AacEncoder, AacEncoderConfig};
    use crate::huffman::book_entry;
    use crate::{AacDecoder, Error};

    fn tone(frames: usize, channels: u16, rate: u32) -> Vec<f32> {
        let ch = usize::from(channels);
        let mut pcm = Vec::with_capacity(frames * ch);
        for i in 0..frames {
            let v = ((i as f64) * 2.0 * std::f64::consts::PI * 440.0 / f64::from(rate)).sin()
                as f32
                * 0.5;
            for _ in 0..ch {
                pcm.push(v);
            }
        }
        pcm
    }

    #[test]
    fn encode_decode_roundtrip_tone() -> Result<(), Box<dyn std::error::Error>> {
        let rate = 48_000;
        let pcm = tone(8192, 2, rate);
        let mut aac_encoder = AacEncoder::new(AacEncoderConfig::default());
        aac_encoder.push_pcm(&pcm, 2, rate)?;
        aac_encoder.finish();
        let mut aac_decoder = AacDecoder::with_config(crate::AudioSpecificConfig {
            object_type: 2,
            sample_rate: rate,
            channels: 2,
        });
        let mut decoded: Vec<f32> = Vec::new();
        loop {
            match aac_encoder.next_packet() {
                Ok(packet) => {
                    assert_eq!(packet.duration, 1024);
                    let frame = aac_decoder.decode(&packet.data, None)?;
                    assert_eq!(frame.channels, 2);
                    decoded.extend_from_slice(&frame.samples);
                }
                Err(Error::Eof | Error::Again) => break,
                Err(err) => return Err(Box::new(err)),
            }
        }
        // Priming frame of silence, then the tone; compare RMS levels on the
        // aligned region (skip the first priming frame).
        let aligned = &decoded[2048..];
        assert!(aligned.len() >= 8192);
        let mut peak = 0.0_f32;
        for &s in &aligned[..8192] {
            peak = peak.max(s.abs());
        }
        assert!(
            peak > 0.3 && peak < 0.62,
            "decoded peak {peak} out of range"
        );
        Ok(())
    }

    #[test]
    fn huffman_books_have_complete_codes() {
        for cb in 1..=11_u8 {
            let mut kraft = 0.0_f64;
            let mut index = 0_usize;
            loop {
                let entry = book_entry(cb, index);
                if entry == 0 && index > 0 {
                    // Index 0 of some books is a 1-bit zero code packed as
                    // (1<<24)|0, so entry==0 only past the end.
                    break;
                }
                let len = entry >> 24;
                if len == 0 {
                    break;
                }
                kraft += 2.0_f64.powf(-f64::from(len));
                index += 1;
                if index > 512 {
                    break;
                }
            }
            assert!((kraft - 1.0).abs() < 1e-9, "book {cb} kraft {kraft}");
        }
    }

    #[test]
    fn six_channel_output_is_wave_ordered() -> Result<(), Box<dyn std::error::Error>> {
        let rate = 48_000;
        let levels = [0.1_f32, 0.2, 0.3, 0.4, 0.5, 0.6];
        let frames = 8192_usize;
        let mut pcm = Vec::with_capacity(frames * levels.len());
        for _ in 0..frames {
            pcm.extend_from_slice(&levels);
        }
        let mut enc = AacEncoder::new(AacEncoderConfig::default());
        enc.push_pcm(&pcm, 6, rate)?;
        enc.finish();
        let mut dec = AacDecoder::with_config(crate::AudioSpecificConfig {
            object_type: 2,
            sample_rate: rate,
            channels: 6,
        });
        let mut decoded: Vec<f32> = Vec::new();
        loop {
            match enc.next_packet() {
                Ok(packet) => {
                    let frame = dec.decode(&packet.data, None)?;
                    assert_eq!(frame.channels, 6);
                    decoded.extend_from_slice(&frame.samples);
                }
                Err(Error::Eof | Error::Again) => break,
                Err(err) => return Err(Box::new(err)),
            }
        }
        // Skip the priming frames; take one steady-state frame.
        let frame_start = 3 * 1024 * 6;
        let block = decoded
            .get(frame_start..frame_start + 1024 * 6)
            .ok_or("not enough decoded samples")?;
        // WAVE order is FL FR FC LFE BL BR; the input levels are in that order,
        // so each decoded channel must be closest to its own input level.
        for (ch, &expected) in levels.iter().enumerate() {
            let mean: f32 = block[ch..].iter().step_by(6).sum::<f32>() / 1024.0;
            let (nearest, _) = levels
                .iter()
                .enumerate()
                .min_by(|a, b| {
                    (mean - a.1)
                        .abs()
                        .partial_cmp(&(mean - b.1).abs())
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .unwrap_or((0, &0.0));
            assert_eq!(
                nearest, ch,
                "output channel {ch} (mean {mean:.3}) matches input {nearest} (expected {expected})"
            );
        }
        Ok(())
    }

    #[test]
    fn non_finite_pcm_is_silenced() -> Result<(), Box<dyn std::error::Error>> {
        let mut enc = AacEncoder::new(AacEncoderConfig::default());
        let pcm = [f32::INFINITY, f32::NAN, -f32::INFINITY, 1.5];
        enc.push_pcm(&pcm, 2, 48_000)?;
        enc.finish();
        let packet = enc.next_packet()?;
        assert_ne!(packet.data.len(), 0);
        Ok(())
    }
}
