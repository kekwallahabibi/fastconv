//! MPEG Layer III encoder: polyphase analysis, long-block MDCT,
//! per-band scalefactor quantization sized to a CBR/VBR frame budget,
//! Huffman packing, and an `Info` header frame.

use crate::tables;
use crate::{BitWriter, ChannelMode, Error, Version};
use std::collections::{HashMap, VecDeque};
use std::sync::OnceLock;

/// Encoder configuration mirroring the rate-control choices of callers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Mp3EncoderConfig {
    /// CBR bitrate in kbps; ignored when `vbr_quality` is set.
    pub bitrate_kbps: u32,
    /// VBR quality index 0 (best) ..= 9 (smallest), see
    /// [`vbr_quality_index`].
    pub vbr_quality: Option<u8>,
}

/// Map a LAME-style quality value (0.0 best ..= 9.0 smallest) to a VBR
/// quality index in `0..=9`.
#[must_use]
pub fn vbr_quality_index(lame_q: f32) -> u8 {
    if !lame_q.is_finite() {
        return 9;
    }
    let rounded = lame_q.round();
    if rounded <= 0.0 {
        0
    } else if rounded >= 9.0 {
        9
    } else {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "rounded value is clamped to 0..=9 above"
        )]
        {
            rounded as u8
        }
    }
}

const VBR_KBPS: [u32; 10] = [320, 288, 256, 224, 192, 160, 128, 96, 64, 48];
/// MPEG-1 `scalefac_compress` with `slen1=4`, `slen2=3` (74 sf bits).
const MPEG1_COMPRESS: u32 = 15;
/// LSF `scalefac_compress` with slen `[4,4,3,3]` (74 sf bits).
const LSF_COMPRESS: u32 = 399;
/// Largest magnitude the escape-free tables represent.
const MAX_Q: i32 = 9;
/// MDCT encoder scale; calibrated against the decoder IMDCT.
const MDCT_SCALE: f32 = 1.0 / 18.0;
/// PCM frames staged before a `produce` pass: bounds the analysis planes
/// (and the internal drain cost) for arbitrarily large push slices.
const PUSH_CHUNK_FRAMES: usize = 65_536;
/// Leading silence prepended to the analysis planes so input sample 0 passes
/// through all 512 taps of the polyphase analysis FIR without startup
/// attenuation (which otherwise lets periodic prefixes alias past true lag).
const PRE_PAD_FRAMES: usize = 512;
/// Inherent MDCT/IMDCT overlap delay (18 subband blocks * 32 samples).
const MDCT_DELAY_FRAMES: u64 = 576;
/// Total raw roundtrip delay in frames (`PRE_PAD_FRAMES + MDCT_DELAY_FRAMES`).
const TOTAL_DELAY_FRAMES: u64 = 512 + MDCT_DELAY_FRAMES;
/// Standard Layer III decoder delay assumed by LAME gapless tags (e.g.
/// `FFmpeg` skips `enc_delay + 529` leading frames and trims `enc_padding - 529`
/// trailing frames).
const LAME_DECODER_DELAY: u64 = 529;
/// Byte offset of the 36-byte LAME tag from the `Info` marker
/// (marker 4 + flags 4 + frames 4 + bytes 4 + TOC 100 + quality 4).
const LAME_TAG_OFFSET: usize = 120;
const LAME_INFO_LEN: usize = LAME_TAG_OFFSET + 36;
const XING_FLAGS_FULL: u32 = 0x0F;
/// Polyphase analysis scale; calibrated against the synthesis filterbank.
const ANALYSIS_SCALE: f32 = 0.03125;

#[derive(Clone, Copy)]
struct StreamParams {
    version: Version,
    rate: u32,
    sr_index_bits: u32,
    band_row: usize,
    channels: u16,
    kbps: u32,
}

/// Search candidate: (global gain, scalefactors, quantized lines,
/// table select, total bits, big-values count).
type PlanCandidate = (i32, [i32; 21], [i32; 576], u32, usize, usize);
/// Chosen candidate: (table select, quantized lines, total bits,
/// big-values count).
type ChosenPlan = (u32, [i32; 576], usize, usize);

/// One quantized granule ready for bit packing.
struct GranulePlan {
    sf: [i32; 21],
    global_gain: i32,
    q: [i32; 576],
    big_values: usize,
    table_select: u32,
    bits: usize,
    compress: u32,
}

pub struct Mp3Encoder {
    config: Mp3EncoderConfig,
    params: Option<StreamParams>,
    planes: Vec<Vec<f32>>,
    analysis_pos: usize,
    subband_blocks: Vec<VecDeque<[f32; 32]>>,
    mdct_prev: [[[f32; 18]; 32]; 2],
    packets: VecDeque<Vec<u8>>,
    tag_frame: Vec<u8>,
    tag_side_bytes: usize,
    tag_has_lame: bool,
    /// Running CRC-16/ARC over the audio frames (Info tag excluded), stored
    /// in the LAME tag's music-CRC field at `finish`.
    music_crc: u16,
    /// True while the first (Info tag) packet is still queued and may be
    /// patched with the final frame/byte counts.
    tag_queued: bool,
    input_frames: u64,
    frames_written: u64,
    bytes_written: u64,
    frame_frac: u32,
    finished: bool,
}

impl Mp3Encoder {
    #[must_use]
    pub fn new(config: Mp3EncoderConfig) -> Self {
        Self {
            config,
            params: None,
            planes: Vec::new(),
            analysis_pos: 0,
            subband_blocks: Vec::new(),
            mdct_prev: [[[0.0; 18]; 32]; 2],
            packets: VecDeque::new(),
            tag_frame: Vec::new(),
            tag_side_bytes: 0,
            tag_has_lame: false,
            music_crc: 0,
            tag_queued: false,
            input_frames: 0,
            frames_written: 0,
            bytes_written: 0,
            frame_frac: 0,
            finished: false,
        }
    }

    fn resolve(&mut self, channels: u16, rate: u32) -> Result<StreamParams, Error> {
        if channels != 1 && channels != 2 {
            return Err(Error::InvalidInput);
        }
        let Some((version, sr_index_bits)) = crate::rate_parts(rate) else {
            return Err(Error::InvalidRate);
        };
        let kbps = if let Some(quality) = self.config.vbr_quality {
            let idx = usize::from(quality.min(9));
            let max_kbps = match version {
                Version::V1 => 320,
                _ => 160,
            };
            VBR_KBPS[idx].min(max_kbps)
        } else if self.config.bitrate_kbps == 0 {
            match version {
                Version::V1 => 192,
                _ => 64,
            }
        } else {
            self.config.bitrate_kbps
        };
        // Layer III only has the table bitrates: snap a request that is not
        // an exact entry to the largest representable value at or below it
        // (the old `rusty_mp3` behavior, e.g. 192 -> 160 at MPEG-2 rates).
        let kbps = crate::snap_bitrate(version, kbps);
        if crate::bitrate_index(version, kbps).is_none() {
            return Err(Error::InvalidRate);
        }
        let params = StreamParams {
            version,
            rate,
            sr_index_bits,
            band_row: crate::band_row(version, sr_index_bits),
            channels,
            kbps,
        };
        match self.params {
            None => {
                self.params = Some(params);
                self.planes = (0..channels)
                    .map(|_| vec![0.0_f32; PRE_PAD_FRAMES])
                    .collect();
                self.subband_blocks = (0..channels).map(|_| VecDeque::new()).collect();
                self.emit_tag_frame(params);
                Ok(params)
            }
            Some(existing) => {
                if existing.channels != channels || existing.rate != rate {
                    return Err(Error::InvalidInput);
                }
                Ok(existing)
            }
        }
    }

    /// Append interleaved `f32` PCM samples.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] for channel counts other than 1/2, partial
    /// frames, changing stream parameters, or use after `finish`;
    /// [`Error::InvalidRate`] for unsupported rates/bitrates;
    /// [`Error::InvalidSample`] for non-finite samples.
    pub fn push_pcm_f32(
        &mut self,
        samples: &[f32],
        channels: u16,
        sample_rate: u32,
    ) -> Result<(), Error> {
        if self.finished {
            return Err(Error::InvalidInput);
        }
        let channel_count = usize::from(channels);
        if channel_count == 0 || !samples.len().is_multiple_of(channel_count) {
            return Err(Error::InvalidInput);
        }
        for &sample in samples {
            if !sample.is_finite() {
                return Err(Error::InvalidSample);
            }
        }
        // Validate before `resolve` commits stream params and queues the tag
        // frame, so a rejected first push leaves no phantom stream behind.
        let params = self.resolve(channels, sample_rate)?;
        let channels = usize::from(params.channels);
        self.input_frames = self
            .input_frames
            .saturating_add(u64::try_from(samples.len() / channels).unwrap_or(u64::MAX));
        // Stage and encode in bounded chunks instead of copying the whole
        // slice first: streaming callers pass very large PCM buffers.
        for block in samples.chunks(PUSH_CHUNK_FRAMES * channels) {
            for (i, &sample) in block.iter().enumerate() {
                // Normalized PCM is [-1, 1]; clipping overdriven input keeps
                // the quantizer's magnitude search bounded (the old crate
                // clipped too).
                self.planes[i % channels].push(sample.clamp(-1.0, 1.0));
            }
            self.produce(false);
        }
        Ok(())
    }

    /// Append interleaved signed-16 little-endian PCM bytes.
    ///
    /// # Errors
    /// Same set as [`Mp3Encoder::push_pcm_f32`], plus
    /// [`Error::InvalidInput`] when the byte length is not a whole number
    /// of frames.
    pub fn push_pcm_s16le(
        &mut self,
        bytes: &[u8],
        channels: u16,
        sample_rate: u32,
    ) -> Result<(), Error> {
        if self.finished {
            return Err(Error::InvalidInput);
        }
        if channels != 1 && channels != 2 {
            return Err(Error::InvalidInput);
        }
        let frame_bytes = usize::from(channels) * 2;
        if !bytes.len().is_multiple_of(frame_bytes) {
            return Err(Error::InvalidInput);
        }
        let params = self.resolve(channels, sample_rate)?;
        let channels = usize::from(params.channels);
        self.input_frames = self
            .input_frames
            .saturating_add(u64::try_from(bytes.len() / frame_bytes).unwrap_or(u64::MAX));
        for block in bytes.chunks(PUSH_CHUNK_FRAMES * frame_bytes) {
            for frame in block.chunks_exact(frame_bytes) {
                for ch in 0..channels {
                    let raw = i16::from_le_bytes([frame[ch * 2], frame[ch * 2 + 1]]);
                    #[allow(
                        clippy::cast_precision_loss,
                        reason = "i16 sample converts to f32 with ample precision for audio"
                    )]
                    let value = f32::from(raw) / 32_768.0;
                    self.planes[ch].push(value);
                }
            }
            self.produce(false);
        }
        Ok(())
    }

    /// Flush remaining samples (zero-padded) so all packets can drain.
    pub fn finish(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        if self.params.is_some() {
            if self.input_frames == 0 {
                // Nothing was ever pushed (only empty slices): the planes
                // hold just the FIR pre-pad, which would otherwise analyze
                // into an extra silent frame. Drop it so an empty stream
                // keeps the single trailing frame.
                for plane in &mut self.planes {
                    plane.clear();
                }
            }
            self.produce(true);
            self.finalize_tag();
        }
    }

    /// Take the next encoded packet.
    ///
    /// # Errors
    /// [`Error::Again`] before `finish` when no complete frame is ready;
    /// [`Error::Eof`] once finished and fully drained.
    pub fn next_packet(&mut self) -> Result<Vec<u8>, Error> {
        match self.packets.pop_front() {
            Some(packet) => {
                // The tag is always the first packet: once it is popped it
                // can no longer be patched in place.
                self.tag_queued = false;
                Ok(packet)
            }
            None => Err(if self.finished {
                Error::Eof
            } else {
                Error::Again
            }),
        }
    }

    /// The finalized `Info` tag frame after [`Mp3Encoder::finish`], with
    /// the same length as the first packet emitted. `None` before finish
    /// or when no stream was ever started.
    #[must_use]
    pub fn lame_tag_frame(&self) -> Option<&[u8]> {
        if self.finished && !self.tag_frame.is_empty() {
            Some(&self.tag_frame)
        } else {
            None
        }
    }

    fn next_frame_bytes(&mut self, params: StreamParams) -> (usize, bool) {
        let coeff = match params.version {
            Version::V1 => 144_u64,
            _ => 72,
        };
        let exact = coeff * u64::from(params.kbps) * 1000;
        let integer = exact / u64::from(params.rate);
        let frac = exact % u64::from(params.rate);
        self.frame_frac += u32::try_from(frac).unwrap_or(0);
        let mut pad = false;
        if u64::from(self.frame_frac) >= u64::from(params.rate) {
            self.frame_frac -= params.rate;
            pad = true;
        }
        (
            usize::try_from(integer).unwrap_or(0) + usize::from(pad),
            pad,
        )
    }

    fn side_bytes(params: StreamParams) -> usize {
        match params.version {
            Version::V1 => {
                if params.channels == 1 {
                    17
                } else {
                    32
                }
            }
            _ => {
                if params.channels == 1 {
                    9
                } else {
                    17
                }
            }
        }
    }

    fn emit_tag_frame(&mut self, params: StreamParams) {
        let side_bytes = Self::side_bytes(params);
        let coeff = match params.version {
            Version::V1 => 144_u64,
            _ => 72,
        };
        // Size the metadata frame like LAME/FFmpeg do: pick the smallest
        // table bitrate whose frame fits the full 156-byte Info+LAME block,
        // so gapless delay/padding survive even at low audio bitrates (the
        // tag frame's bitrate need not match the audio rate; decoders skip
        // it). Sizing directly also leaves the audio padding cadence
        // (`frame_frac`) untouched.
        let needed = u64::try_from(4 + side_bytes + LAME_INFO_LEN).unwrap_or(0);
        let table = match params.version {
            Version::V1 => crate::BITRATES_MPEG1,
            Version::V2 | Version::V25 => crate::BITRATES_MPEG2,
        };
        let tag_kbps = table
            .iter()
            .copied()
            .filter(|&kbps| kbps > 0)
            .find(|&kbps| coeff * u64::from(kbps) * 1000 / u64::from(params.rate) >= needed);
        let Some(tag_kbps) = tag_kbps else {
            // No table frame can hold the tag block: emit no metadata frame,
            // so the first packet stays real audio (and the frame counter is
            // not advanced by a frame that is never written).
            self.tag_frame = Vec::new();
            self.tag_side_bytes = 0;
            return;
        };
        let frame_bytes =
            usize::try_from(coeff * u64::from(tag_kbps) * 1000 / u64::from(params.rate))
                .unwrap_or(0);
        let header_params = StreamParams {
            kbps: tag_kbps,
            ..params
        };
        let mut frame = vec![0_u8; frame_bytes];
        frame[..4].copy_from_slice(&frame_header(header_params, false));
        // Side information stays all-zero: players recognize the Info
        // tag by the zeroed side-info block, and granule fields read as
        // silent (part2_3_length 0) for players that decode it anyway.
        // Placeholder counts are patched at finish.
        self.tag_side_bytes = side_bytes;
        self.tag_has_lame = false;
        let tag_offset = 4 + side_bytes;
        if frame.len() >= tag_offset + LAME_INFO_LEN {
            // Room for Info marker, flags, counts, linear CBR TOC, quality
            // and the 36-byte LAME gapless tag (delay/padding/CRC finalized
            // at finish).
            frame[tag_offset..tag_offset + 4].copy_from_slice(b"Info");
            frame[tag_offset + 4..tag_offset + 8].copy_from_slice(&XING_FLAGS_FULL.to_be_bytes());
            for (i, slot) in frame[tag_offset + 16..tag_offset + 116]
                .iter_mut()
                .enumerate()
            {
                *slot = u8::try_from(i * 256 / 100).unwrap_or(0);
            }
            let lame = tag_offset + LAME_TAG_OFFSET;
            frame[lame..lame + 9].copy_from_slice(b"LAMEfcmp3");
            // Revision 0 (high nibble), CBR method 1 (low nibble).
            frame[lame + 9] = 0x01;
            // Misc byte: source-rate enum (bits 6-7: 0 = <=32 kHz, 1 = 44.1,
            // 2 = 48) and stereo mode (bits 2-4: 0 mono, 1 stereo). The
            // bitrate byte at lame+20 stays 0 on purpose: writing 128..=131
            // there forms an H.263 start code that misleads FFmpeg's prober
            // on tiny files (the predecessor crate's documented hazard).
            let src_rate: u8 = match params.rate {
                44_100 => 1,
                48_000 => 2,
                _ => 0,
            };
            let stereo = u8::from(params.channels != 1);
            frame[lame + 24] = (src_rate << 6) | (stereo << 2);
            self.tag_has_lame = true;
        }
        // Xing/Info counts exclude the metadata frame itself, while the byte
        // count includes it.
        self.bytes_written += u64::try_from(frame_bytes).unwrap_or(0);
        self.tag_frame.clone_from(&frame);
        self.packets.push_back(frame);
        self.tag_queued = true;
    }

    fn finalize_tag(&mut self) {
        if self.tag_frame.is_empty() {
            return;
        }
        let gapless = self.params.map(|params| {
            let spf = u64::try_from(params.version.samples_per_frame()).unwrap_or(1152);
            let emitted = self.frames_written.saturating_mul(spf);
            let trail =
                emitted.saturating_sub(TOTAL_DELAY_FRAMES.saturating_add(self.input_frames));
            let enc_delay = TOTAL_DELAY_FRAMES
                .saturating_sub(LAME_DECODER_DELAY)
                .min(0xFFF);
            let enc_padding = trail.saturating_add(LAME_DECODER_DELAY).min(0xFFF);
            (
                u16::try_from(enc_delay).unwrap_or(0),
                u16::try_from(enc_padding).unwrap_or(0),
            )
        });
        let frames = u32::try_from(self.frames_written).unwrap_or(0);
        let bytes = u32::try_from(self.bytes_written).unwrap_or(0);
        // Patch the queued first packet too, if it has not been drained
        // yet, so streaming callers that write packets verbatim (rather
        // than substituting `lame_tag_frame`) still emit final counts.
        if self.tag_queued
            && let Some(front) = self.packets.front_mut()
            && front.len() == self.tag_frame.len()
        {
            patch_tag_frame(
                front,
                self.tag_side_bytes,
                self.tag_has_lame,
                frames,
                bytes,
                self.music_crc,
                gapless,
            );
        }
        patch_tag_frame(
            &mut self.tag_frame,
            self.tag_side_bytes,
            self.tag_has_lame,
            frames,
            bytes,
            self.music_crc,
            gapless,
        );
    }

    fn produce(&mut self, flushing: bool) {
        let Some(params) = self.params else {
            return;
        };
        let channels = usize::from(params.channels);
        let matrix = crate::modulation_matrix();
        let mut total = self.planes.first().map_or(0, Vec::len);
        loop {
            let pos = self.analysis_pos;
            if flushing {
                if pos >= total {
                    break;
                }
            } else if pos + 512 > total {
                break;
            }
            for ch in 0..channels {
                let block = analysis_block(matrix, &self.planes[ch], pos);
                self.subband_blocks[ch].push_back(block);
            }
            self.analysis_pos += 32;
            if self.analysis_pos >= 1_000_000 {
                // The cursor can step up to 31 samples past the stored data
                // when flushing: never drain more than the plane holds.
                let drain = self
                    .analysis_pos
                    .min(self.planes.first().map_or(0, Vec::len));
                for plane in &mut self.planes {
                    plane.drain(..drain);
                }
                self.analysis_pos -= drain;
                // The planes shrank by `drain`: without this the loop keeps
                // analyzing against the pre-drain length (silent blocks) and
                // the next drain would exceed the shortened plane.
                total = self.planes.first().map_or(0, Vec::len);
            }
        }
        let blocks_per_frame = params.version.samples_per_frame() / 32;
        loop {
            let ready = self
                .subband_blocks
                .iter()
                .all(|queue| queue.len() >= blocks_per_frame);
            if !ready {
                if flushing {
                    let any = self.subband_blocks.iter().any(|queue| !queue.is_empty());
                    if !any {
                        break;
                    }
                    for queue in &mut self.subband_blocks {
                        while queue.len() < blocks_per_frame {
                            queue.push_back([0.0; 32]);
                        }
                    }
                } else {
                    break;
                }
            }
            let frame = self.encode_frame(params);
            self.packets.push_back(frame);
        }
        if flushing {
            // Reconstructing the last granule needs the next one: emit one
            // trailing zero frame so the MDCT overlap and FIR tail drain.
            for queue in &mut self.subband_blocks {
                while queue.len() < blocks_per_frame {
                    queue.push_back([0.0; 32]);
                }
            }
            let frame = self.encode_frame(params);
            self.packets.push_back(frame);
        }
    }

    fn encode_frame(&mut self, params: StreamParams) -> Vec<u8> {
        let channels = usize::from(params.channels);
        let granules = params.version.granules();
        let blocks_per_frame = params.version.samples_per_frame() / 32;
        // Take this frame's analysis blocks per channel.
        let mut blocks: Vec<Vec<[f32; 32]>> = Vec::with_capacity(channels);
        for queue in &mut self.subband_blocks {
            let mut taken = Vec::with_capacity(blocks_per_frame);
            for _ in 0..blocks_per_frame {
                taken.push(queue.pop_front().unwrap_or([0.0; 32]));
            }
            blocks.push(taken);
        }
        // MDCT per granule/channel.
        let mut spectra: Vec<[[f32; 576]; 2]> = vec![[[0.0_f32; 576]; 2]; granules];
        for (ch, channel_blocks) in blocks.iter().enumerate().take(channels) {
            for (gr, spectrum_pair) in spectra.iter_mut().enumerate() {
                for subband in 0..32 {
                    let mut input = [0.0_f32; 36];
                    input[0..18].copy_from_slice(&self.mdct_prev[ch][subband]);
                    let mut current = [0.0_f32; 18];
                    for (i, slot) in current.iter_mut().enumerate() {
                        *slot = channel_blocks[gr * 18 + i][subband];
                    }
                    input[18..36].copy_from_slice(&current);
                    self.mdct_prev[ch][subband] = current;
                    let mut coeffs = [0.0_f32; 18];
                    for (k, slot) in coeffs.iter_mut().enumerate() {
                        let mut acc = 0.0_f32;
                        for (n, &sample) in input.iter().enumerate() {
                            #[allow(
                                clippy::cast_precision_loss,
                                reason = "small non-negative indices convert exactly"
                            )]
                            let nf = n as f32;
                            #[allow(
                                clippy::cast_precision_loss,
                                reason = "small non-negative indices convert exactly"
                            )]
                            let kf = k as f32;
                            let arg = (nf + 0.5 + 9.0) * (kf + 0.5) * core::f32::consts::TAU / 36.0;
                            // Odd subbands carry the (-1)^n frequency
                            // inversion of the decoder IMDCT; folding it
                            // into the forward transform here makes the
                            // pair exact.
                            let invert = subband % 2 == 1 && n % 2 == 1;
                            let signed = if invert { -sample } else { sample };
                            acc += signed * crate::long_window(n) * arg.cos();
                        }
                        *slot = acc * MDCT_SCALE;
                    }
                    spectrum_pair[ch][subband * 18..subband * 18 + 18].copy_from_slice(&coeffs);
                }
                // Inverse of the decoder's inter-subband alias reduction, so
                // the stored spectrum survives the decoder's butterfly.
                alias_expand(&mut spectrum_pair[ch]);
            }
        }
        let (frame_bytes, padding) = self.next_frame_bytes(params);
        let side_bytes = Self::side_bytes(params);
        let main_bits_total = frame_bytes.saturating_sub(4 + side_bytes) * 8;
        let units = granules * channels;
        // Quantize with equal budgets, then redistribute leftover bits
        // to the first saturated granule for a second pass. Budgets
        // never sum past the frame total.
        // The 12-bit `part2_3_length` field caps one granule's data at 4095
        // bits; budgets above that could not be described in the side info.
        let equal = (main_bits_total / units.max(1)).min(0xFFF);
        let spectra_flat: Vec<&[f32; 576]> = spectra
            .iter()
            .flat_map(|per_channel| per_channel.iter().take(channels))
            .collect();
        let mut budgets = vec![equal; units];
        let mut plans: Vec<GranulePlan> = Vec::new();
        for pass in 0..2 {
            plans = spectra_flat
                .iter()
                .zip(&budgets)
                .map(|(spectrum, &budget)| quantize_granule(spectrum, params, budget))
                .collect();
            let used_total: usize = plans.iter().map(|plan| plan.bits).sum();
            let leftover = main_bits_total.saturating_sub(used_total);
            if pass == 1 || leftover == 0 {
                break;
            }
            // Give every unit back what it used plus an even share of the
            // leftover: the summed budgets stay at most the frame total, so
            // the written granules can never overrun the frame.
            let share = leftover / units.max(1);
            let extra = leftover % units.max(1);
            for (unit, budget) in budgets.iter_mut().enumerate() {
                *budget = plans[unit]
                    .bits
                    .saturating_add(share + usize::from(unit < extra))
                    .min(0xFFF);
            }
        }
        // Pack bits: all side information first, then granule data in
        // granule-major, channel-minor order.
        let mut writer = BitWriter::new();
        write_side_info_header(&mut writer, params);
        for plan in &plans {
            write_granule_side_info(&mut writer, params, plan);
        }
        for plan in &plans {
            write_granule_data(&mut writer, params, plan);
        }
        let mut frame = Vec::from(frame_header(params, padding));
        frame.extend_from_slice(&writer.finish());
        self.seal_frame(frame, frame_bytes)
    }

    /// Pad a finished audio frame to its declared length and fold it into
    /// the stream counters (byte/frame totals and the LAME music CRC).
    fn seal_frame(&mut self, mut frame: Vec<u8>, frame_bytes: usize) -> Vec<u8> {
        // The granule budgets keep the payload inside the frame; a longer
        // write would be silently truncated, so catch it in tests.
        debug_assert!(
            frame.len() <= frame_bytes,
            "MP3 frame payload {} exceeds {} bytes",
            frame.len(),
            frame_bytes
        );
        frame.resize(frame_bytes, 0);
        self.music_crc = crc16_update(self.music_crc, &frame);
        self.bytes_written += u64::try_from(frame_bytes).unwrap_or(0);
        self.frames_written += 1;
        frame
    }
}

fn patch_tag_frame(
    frame: &mut [u8],
    tag_side_bytes: usize,
    has_lame: bool,
    frames: u32,
    bytes: u32,
    music_crc: u16,
    gapless: Option<(u16, u16)>,
) {
    let tag_offset = 4 + tag_side_bytes;
    let at = tag_offset + 8;
    if frame.len() >= at + 8 {
        frame[at..at + 4].copy_from_slice(&frames.to_be_bytes());
        frame[at + 4..at + 8].copy_from_slice(&bytes.to_be_bytes());
    }
    if has_lame && frame.len() >= tag_offset + LAME_INFO_LEN {
        let lame = tag_offset + LAME_TAG_OFFSET;
        // Music length (whole stream, tag frame included — the same value
        // as the Xing byte count) and music CRC over the audio frames.
        frame[lame + 28..lame + 32].copy_from_slice(&bytes.to_be_bytes());
        frame[lame + 32..lame + 34].copy_from_slice(&music_crc.to_be_bytes());
        if let Some((enc_delay, enc_padding)) = gapless {
            frame[lame + 21] = u8::try_from(enc_delay >> 4).unwrap_or(0);
            frame[lame + 22] =
                u8::try_from(((enc_delay & 0x0F) << 4) | (enc_padding >> 8)).unwrap_or(0);
            frame[lame + 23] = u8::try_from(enc_padding & 0xFF).unwrap_or(0);
        }
        // Tag CRC covers every frame byte before this field (LAME writer
        // convention); it must come after all other fields are final.
        let crc = lame_tag_crc16(&frame[..lame + 34]);
        frame[lame + 34..lame + 36].copy_from_slice(&crc.to_be_bytes());
    }
}

/// Reflected CRC-16/IBM (poly `0xA001`) continued from `crc` over `bytes`
/// (the LAME tag CRC and the music CRC both use this CRC-16/ARC).
fn crc16_update(mut crc: u16, bytes: &[u8]) -> u16 {
    for &byte in bytes {
        crc ^= u16::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xA001
            } else {
                crc >> 1
            };
        }
    }
    crc
}

/// Tag CRC: reflected CRC-16/IBM (init `0`) over every Info-frame byte
/// before the CRC field itself, stored big-endian at LAME tag bytes 34..36.
fn lame_tag_crc16(bytes: &[u8]) -> u16 {
    crc16_update(0, bytes)
}

/// Forward alias reduction: the transpose of the decoder's butterfly, applied
/// to each long-block spectrum after the MDCT.
fn alias_expand(lines: &mut [f32; 576]) {
    for boundary in 1..32_usize {
        let base = boundary * 18;
        for j in 0..8_usize {
            let (cs, sn) = tables::CSA[j];
            let lower = base - 1 - j;
            let upper = base + j;
            let a = lines[lower];
            let b = lines[upper];
            lines[lower] = a * cs + b * sn;
            lines[upper] = -a * sn + b * cs;
        }
    }
}

fn analysis_block(matrix: &[[f32; 32]], plane: &[f32], pos: usize) -> [f32; 32] {
    // Transpose of the synthesis FIR: subband block for PCM starting at
    // `pos` uses the 512 samples starting there.
    let mut out = [0.0_f32; 32];
    for (m, row) in matrix.iter().enumerate() {
        let sample = plane.get(pos + m).copied().unwrap_or(0.0);
        if sample != 0.0 {
            for (slot, &coef) in out.iter_mut().zip(row.iter()) {
                *slot += coef * sample;
            }
        }
    }
    for slot in &mut out {
        *slot *= ANALYSIS_SCALE;
    }
    out
}

fn frame_header(params: StreamParams, padding: bool) -> [u8; 4] {
    let bitrate_index = crate::bitrate_index(params.version, params.kbps).unwrap_or(9);
    let mut bytes = [0xFF_u8, 0xE0, 0, 0];
    let version_bits = u8::try_from(params.version.header_bits()).unwrap_or(0);
    let bitrate_bits = u8::try_from(bitrate_index).unwrap_or(0);
    let sr_bits = u8::try_from(params.sr_index_bits).unwrap_or(0);
    bytes[1] |= (version_bits << 3) | 0b11;
    bytes[2] = (bitrate_bits << 4) | (sr_bits << 2) | (u8::from(padding) << 1);
    let mode = if params.channels == 1 {
        ChannelMode::SingleChannel
    } else {
        ChannelMode::Stereo
    };
    let mode_bits = u8::try_from(mode.bits()).unwrap_or(0);
    let ext_bits = u8::try_from(mode.mode_ext()).unwrap_or(0);
    bytes[3] = (mode_bits << 6) | (ext_bits << 4);
    bytes
}

fn write_side_info_header(writer: &mut BitWriter, params: StreamParams) {
    if params.version.is_lsf() {
        writer.write(0, 8);
        writer.write(0, u32::from(params.channels));
    } else {
        writer.write(0, 9);
        writer.write(0, if params.channels == 2 { 3 } else { 5 });
        for _ in 0..params.channels {
            writer.write(0, 4);
        }
    }
}

fn write_granule_side_info(writer: &mut BitWriter, params: StreamParams, plan: &GranulePlan) {
    writer.write(u32::try_from(plan.bits.min(0xFFF)).unwrap_or(0), 12);
    writer.write(u32::try_from(plan.big_values.min(288)).unwrap_or(0), 9);
    writer.write(
        u32::try_from(plan.global_gain.clamp(0, 255)).unwrap_or(0),
        8,
    );
    if params.version.is_lsf() {
        writer.write(plan.compress, 9);
    } else {
        writer.write(plan.compress, 4);
    }
    writer.write(0, 1);
    writer.write(plan.table_select, 5);
    writer.write(plan.table_select, 5);
    writer.write(0, 5);
    writer.write(15, 4);
    writer.write(7, 3);
    if !params.version.is_lsf() {
        writer.write(0, 1);
    }
    writer.write(0, 1);
    writer.write(0, 1);
}

fn write_granule_data(writer: &mut BitWriter, params: StreamParams, plan: &GranulePlan) {
    let granule_start = writer.bits_written();
    // Scalefactors (absolute values).
    if params.version.is_lsf() {
        let slen = lsf_slen(plan.compress);
        let nsf = tables::LSF_NSF[0][0];
        let mut j = 0_usize;
        for region in 0..4 {
            for _ in 0..nsf[region] {
                writer.write(
                    u32::try_from(plan.sf.get(j).copied().unwrap_or(0)).unwrap_or(0),
                    slen[region],
                );
                j += 1;
            }
        }
    } else {
        let idx = usize::try_from(plan.compress).unwrap_or(0) % 16;
        let slen1 = u32::from(tables::SLEN1[idx]);
        let slen2 = u32::from(tables::SLEN2[idx]);
        let mut j = 0_usize;
        for group in 0..4 {
            let slen = if group < 2 { slen1 } else { slen2 };
            let n = if group == 0 { 6 } else { 5 };
            for _ in 0..n {
                writer.write(
                    u32::try_from(plan.sf.get(j).copied().unwrap_or(0)).unwrap_or(0),
                    slen,
                );
                j += 1;
            }
        }
    }
    // Huffman pairs, with escape (linbits) extension for magnitudes
    // above the table symbol maximum of 15.
    let codes = encode_pair_codes();
    let entries = codes.get(vlc_index(plan.table_select));
    let linbits =
        u32::from(tables::HUFF_DATA[usize::try_from(plan.table_select).unwrap_or(0).min(31)].1);
    let mut pos = 0_usize;
    while pos < plan.big_values * 2 && pos + 1 < 576 {
        let x = plan.q[pos];
        let y = plan.q[pos + 1];
        let ax = x.unsigned_abs();
        let ay = y.unsigned_abs();
        let sx = ax.min(15);
        let sy = ay.min(15);
        let packed: u16 = if sx != 0 && sy != 0 {
            (u16::try_from(sx).unwrap_or(0) << 5) | 16 | u16::try_from(sy).unwrap_or(0)
        } else if sx != 0 {
            u16::try_from(sx).unwrap_or(0) << 5
        } else {
            u16::try_from(sy).unwrap_or(0)
        };
        if let Some(entries) = entries {
            // Representation is guaranteed by the quantizer; fall back
            // to the zero pair defensively rather than desynchronizing.
            let entry = entries.get(&packed).or_else(|| entries.get(&0));
            if let Some(&(_, code, len)) = entry {
                writer.write(code, u32::from(len));
            }
        }
        if ax > 0 {
            if ax >= 15 && linbits > 0 {
                writer.write(ax - 15, linbits);
            }
            writer.write(u32::from(x < 0), 1);
        }
        if ay > 0 {
            if ay >= 15 && linbits > 0 {
                writer.write(ay - 15, linbits);
            }
            writer.write(u32::from(y < 0), 1);
        }
        pos += 2;
    }
    // count1 zero quads (table 32, symbol 0: codeword 1, length 1), only
    // up to the granule length recorded in `part2_3_length`.
    let granule_end = granule_start + plan.bits;
    let mut quad_pos = plan.big_values * 2;
    while quad_pos <= 572 && writer.bits_written() < granule_end {
        writer.write(1, 1);
        quad_pos += 4;
    }
}

fn lsf_slen(compress: u32) -> [u32; 4] {
    // Only compress values this encoder emits are supported:
    // 399 -> expand(399,5,4,4) = [4,4,3,3]; 0 -> all zero widths.
    if compress == 0 {
        [0, 0, 0, 0]
    } else {
        [4, 4, 3, 3]
    }
}

fn sf_limits(params: StreamParams) -> ([i32; 21], usize, u32) {
    let mut limits = [0_i32; 21];
    for (band, slot) in limits.iter_mut().enumerate() {
        *slot = if band < 11 { 15 } else { 7 };
    }
    let compress = if params.version.is_lsf() {
        LSF_COMPRESS
    } else {
        MPEG1_COMPRESS
    };
    (limits, 74, compress)
}

fn table_for_max(max_q: i32) -> u32 {
    // Largest representable magnitude per table: 1 -> 1, 2 -> 2, 5 -> 3,
    // 7 -> 5, 10 -> 7, 13/15 -> 15.
    match max_q {
        ..=1 => 1,
        2 => 2,
        3 => 5,
        4..=5 => 7,
        6..=7 => 10,
        8..=12 => 13,
        _ => 15,
    }
}

fn i32_to_f32(value: i32) -> f32 {
    #[allow(
        clippy::cast_precision_loss,
        reason = "gain and scalefactor integers are small"
    )]
    {
        value as f32
    }
}

fn f32_to_i32(value: f32) -> i32 {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "caller clamps ranges before conversion"
    )]
    {
        value as i32
    }
}

fn quantize_with_gg(
    x: &[f32; 576],
    params: StreamParams,
    gg: i32,
    use_sf: bool,
    sf_abs: &[i32; 21],
) -> ([i32; 21], [i32; 576], i32) {
    let mut q = [0_i32; 576];
    let mut max_q = 0_i32;
    let row = params.band_row;
    let mut start = 0_usize;
    for (band, &width_u8) in tables::BAND_SIZE_LONG[row].iter().enumerate() {
        let width = usize::from(width_u8);
        let band_sf = if use_sf && band < 21 { sf_abs[band] } else { 0 };
        let denom = (0.25 * i32_to_f32(gg - 210 - 2 * band_sf)).exp2();
        if let Some(band_x) = x.get(start..start + width) {
            for (slot, &sample) in q[start..start + width].iter_mut().zip(band_x.iter()) {
                let magnitude = (sample.abs() / denom).powf(0.75);
                let qi = f32_to_i32(magnitude.round());
                *slot = if sample < 0.0 { -qi } else { qi };
                max_q = max_q.max(qi);
            }
        }
        start += width;
    }
    (*sf_abs, q, max_q)
}

fn scalefactors_abs(x: &[f32; 576], params: StreamParams, use_sf: bool) -> [i32; 21] {
    let (limits, _, _) = sf_limits(params);
    let mut sf = [0_i32; 21];
    if !use_sf {
        return sf;
    }
    let row = params.band_row;
    for band in 0..21 {
        let width = usize::from(tables::BAND_SIZE_LONG[row][band]);
        let start: usize = tables::BAND_SIZE_LONG[row][..band]
            .iter()
            .map(|&w| usize::from(w))
            .sum();
        let band_max = (0..width)
            .filter_map(|i| x.get(start + i).copied())
            .fold(0.0_f32, |acc, v| acc.max(v.abs()));
        if band_max > 0.0 {
            // Absolute scalefactor that quantizes this band\'s maximum
            // to about six at global gain 210 (see module docs):
            // sf = (8/3) log2(6) - 2 log2(bandmax).
            let value = 6.893 - 2.0 * band_max.log2();
            sf[band] = f32_to_i32(value.round()).clamp(0, limits[band]);
        }
    }
    sf
}

fn plan_bits(q: &[i32; 576], table_select: u32, sf_bits: usize, budget: usize) -> (usize, usize) {
    let mut last_nonzero_pair: Option<usize> = None;
    for pair in 0..288 {
        if q[pair * 2] != 0 || q[pair * 2 + 1] != 0 {
            last_nonzero_pair = Some(pair);
        }
    }
    let big_values = last_nonzero_pair.map_or(0, |pair| pair + 1);
    let codes = encode_pair_codes();
    let entries = codes.get(vlc_index(table_select));
    let mut bits = sf_bits;
    let linbits =
        usize::from(tables::HUFF_DATA[usize::try_from(table_select).unwrap_or(0).min(31)].1);
    for pair in 0..big_values {
        let x = q[pair * 2];
        let y = q[pair * 2 + 1];
        let ax = x.unsigned_abs();
        let ay = y.unsigned_abs();
        let sx = ax.min(15);
        let sy = ay.min(15);
        let packed: u16 = if sx != 0 && sy != 0 {
            (u16::try_from(sx).unwrap_or(0) << 5) | 16 | u16::try_from(sy).unwrap_or(0)
        } else if sx != 0 {
            u16::try_from(sx).unwrap_or(0) << 5
        } else {
            u16::try_from(sy).unwrap_or(0)
        };
        if let Some(entries) = entries {
            match entries.get(&packed) {
                Some(&(_, _, len)) => {
                    bits += usize::from(len);
                }
                None => return (usize::MAX, big_values),
            }
        }
        bits += usize::from(ax != 0) + usize::from(ay != 0);
        if linbits > 0 {
            if ax >= 15 {
                bits += linbits;
            }
            if ay >= 15 {
                bits += linbits;
            }
        }
    }
    let covered = big_values * 2;
    if covered <= 572 {
        // count1 quads are optional padding: write only as many as the
        // granule budget can describe in `part2_3_length`.
        let needed = (572 - covered) / 4 + 1;
        bits += needed.min(budget.saturating_sub(bits));
    }
    (bits, big_values)
}

fn vlc_index(table_select: u32) -> usize {
    usize::from(tables::HUFF_DATA[usize::try_from(table_select).unwrap_or(0).min(31)].0)
}

fn packed_pair(x: i32, y: i32) -> u16 {
    let ax = x.unsigned_abs();
    let ay = y.unsigned_abs();
    if ax != 0 && ay != 0 {
        (u16::try_from(ax).unwrap_or(0) << 5) | 16 | u16::try_from(ay).unwrap_or(0)
    } else if ax != 0 {
        u16::try_from(ax).unwrap_or(0) << 5
    } else {
        u16::try_from(ay).unwrap_or(0)
    }
}

/// The specification pair tables are sparse: not every (x, y) combination
/// within the table's magnitude range has a codeword. Rewrite any
/// unrepresentable pair to the closest representable smaller pair so the
/// packed bitstream always matches the decoder's tables.
fn fix_pairs(q: &mut [i32; 576], table_select: u32) -> i32 {
    let codes = encode_pair_codes();
    let Some(entries) = codes.get(vlc_index(table_select)) else {
        return i32::MAX;
    };
    let mut damage = 0_i32;
    for pair in 0..288 {
        let x = q[pair * 2];
        let y = q[pair * 2 + 1];
        if entries.contains_key(&packed_pair(x, y)) {
            continue;
        }
        // Search nearby representable pairs by increasing total
        // magnitude reduction, preferring to keep the larger component.
        let sx = x.signum();
        let sy = y.signum();
        let ax = x.unsigned_abs();
        let ay = y.unsigned_abs();
        let mut found: Option<(i32, i32)> = None;
        'search: for reduction in 1..=(ax + ay) {
            for cut_x in 0..=reduction.min(ax) {
                let cut_y = reduction - cut_x;
                if cut_y > ay {
                    continue;
                }
                let cx = x - sx * i32::try_from(cut_x).unwrap_or(0);
                let cy = y - sy * i32::try_from(cut_y).unwrap_or(0);
                if entries.contains_key(&packed_pair(cx, cy)) {
                    found = Some((cx, cy));
                    damage += i32::try_from(reduction).unwrap_or(0);
                    break 'search;
                }
            }
        }
        let (cx, cy) = found.unwrap_or((0, 0));
        q[pair * 2] = cx;
        q[pair * 2 + 1] = cy;
    }
    damage
}

#[allow(
    clippy::too_many_lines,
    reason = "gain search with table selection and repair fallback forms one quantization decision"
)]
fn quantize_granule(x: &[f32; 576], params: StreamParams, budget: usize) -> GranulePlan {
    let budget = budget.min(0xFFF);
    let (limits, sf_bits_full, compress_full) = sf_limits(params);
    let _ = limits;
    let use_sf = budget > sf_bits_full;
    let sf_bits = if use_sf { sf_bits_full } else { 0 };
    let compress = if use_sf { compress_full } else { 0 };
    let mut lo = 0_i32;
    let mut hi = 255_i32;
    let mut best: Option<PlanCandidate> = None;
    // Binary search the smallest global gain whose plan fits the budget.
    // Pair tables below the largest escape-free table (select 15) are
    // sparse, so a candidate may need magnitude-preserving pair
    // repair; when repair would alter any pair, the complete table is
    // preferred when it fits.
    let sf_abs = scalefactors_abs(x, params, use_sf);
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let (sf, q, max_q) = quantize_with_gg(x, params, mid, use_sf, &sf_abs);
        if max_q > 8206 {
            lo = mid + 1;
            continue;
        }
        let mut chosen: Option<ChosenPlan> = None;
        if max_q <= MAX_Q {
            let select0 = table_for_max(max_q);
            let mut q_fixed = q;
            let damage = fix_pairs(&mut q_fixed, select0);
            let (bits0, big0) = plan_bits(&q_fixed, select0, sf_bits, budget);
            if damage == 0 {
                chosen = Some((select0, q_fixed, bits0, big0));
            } else {
                // Complete-grid table represents every pair exactly.
                let (bits14, big14) = plan_bits(&q, 15, sf_bits, budget);
                if bits14 <= budget {
                    chosen = Some((15, q, bits14, big14));
                } else if bits0 <= budget {
                    chosen = Some((select0, q_fixed, bits0, big0));
                }
            }
        } else if max_q <= 15 {
            let (bits14, big14) = plan_bits(&q, 15, sf_bits, budget);
            if bits14 <= budget {
                chosen = Some((15, q, bits14, big14));
            }
        } else {
            // Escape table (24) with enough linbits for the peak.
            let need = max_q - 15;
            let mut select = 31_u32;
            for cand in 24..32_u32 {
                let lb = i32::from(tables::HUFF_DATA[usize::try_from(cand).unwrap_or(0)].1);
                if (1_i64 << lb) > i64::from(need) {
                    select = cand;
                    break;
                }
            }
            let (bits_e, big_e) = plan_bits(&q, select, sf_bits, budget);
            if bits_e <= budget {
                chosen = Some((select, q, bits_e, big_e));
            }
        }
        match chosen {
            Some((select, q_fixed, bits, big_values)) if bits <= budget => {
                best = Some((mid, sf, q_fixed, select, bits, big_values));
                hi = mid - 1;
            }
            _ => {
                lo = mid + 1;
            }
        }
    }
    if let Some((gg, sf, q, select, bits, big_values)) = best {
        return GranulePlan {
            sf,
            global_gain: gg,
            q,
            big_values,
            table_select: select,
            bits,
            compress,
        };
    }
    // Fallback: coarsest gain, then truncate pairs until it fits.
    let (sf, mut q, max_q) = quantize_with_gg(x, params, 255, use_sf, &sf_abs);
    let select = if max_q > 15 {
        31
    } else if max_q > MAX_Q {
        15
    } else {
        table_for_max(max_q)
    };
    fix_pairs(&mut q, select);
    let (mut bits, mut big_values) = plan_bits(&q, select, sf_bits, budget);
    while bits > budget && big_values > 0 {
        big_values -= 1;
        for slot in &mut q[big_values * 2..] {
            *slot = 0;
        }
        let (reduced, _) = plan_bits(&q, select, sf_bits, budget);
        bits = reduced;
        if bits == usize::MAX {
            bits = budget + 1;
            break;
        }
    }
    GranulePlan {
        sf,
        global_gain: 255,
        q,
        big_values,
        table_select: select,
        bits,
        compress,
    }
}

type PadCodeMap = HashMap<u16, (u16, u32, u8)>;

fn encode_pair_codes() -> &'static Vec<PadCodeMap> {
    static CODES: OnceLock<Vec<PadCodeMap>> = OnceLock::new();
    CODES.get_or_init(|| {
        // Sequential assignment in specification table order, matching
        // the decoder: each entry takes the next code at its length.
        let mut tables: Vec<PadCodeMap> = vec![HashMap::new()];
        let mut offset = 0_usize;
        for &size_minus_one in tables::HUFF_TABLE_SIZES_MINUS_ONE {
            let count = size_minus_one + 1;
            let slice = &tables::HUFF_LENS[offset..offset + count];
            let syms = &tables::HUFF_SYMBOLS[offset..offset + count];
            let mut map = HashMap::new();
            let mut code: u32 = 0;
            for (i, &len_byte) in slice.iter().enumerate() {
                let len = u32::from(len_byte);
                if len == 0 || len > 32 {
                    continue;
                }
                let raw = u16::from(syms[i]);
                let x = raw >> 4;
                let y = raw & 0x0F;
                let packed = (x << 5) | (if x != 0 && y != 0 { 16 } else { 0 }) | y;
                #[allow(
                    clippy::cast_possible_truncation,
                    reason = "codeword lengths fit in u8 by construction"
                )]
                let len_u8 = len as u8;
                map.insert(packed, (packed, code >> (32 - len), len_u8));
                code = code.wrapping_add(1_u32 << (32 - len));
            }
            tables.push(map);
            offset += count;
        }
        tables
    })
}
