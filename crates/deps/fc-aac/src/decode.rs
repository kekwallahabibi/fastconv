//! AAC-LC decoder: raw-data-block syntax (ISO/IEC 14496-3 section 4.5),
//! per-channel spectral decoding, joint-stereo tools, and IMDCT synthesis.

#![allow(
    clippy::cast_precision_loss,
    reason = "bin/window indices are far below 2^24 and exact in f32"
)]

use crate::bits::BitReader;
use crate::dsp::{FftScratch, WindowHalves, imdct};
use crate::huffman::{
    INTENSITY_HCB, INTENSITY_HCB2, NOISE_HCB, RESERVED_HCB, ZERO_HCB, decode_scalefactor,
    decode_spectral_index, pair_magnitudes, pair_signed, pow43, quad_magnitudes, quad_signed,
};
use crate::tables::{TNS_MAX_LONG_BANDS, TNS_MAX_SHORT_BANDS, swb_offsets};
use crate::{
    AdtsHeader, AudioSpecificConfig, DecodedAudio, Error, Result, is_adts, parse_adts,
    sample_rate_for_index, sf_index_for_rate,
};

const ONLY_LONG: u8 = 0;
const LONG_START: u8 = 1;
const EIGHT_SHORT: u8 = 2;
const LONG_STOP: u8 = 3;

const ID_SCE: u32 = 0;
const ID_CPE: u32 = 1;
const ID_LFE: u32 = 3;
const ID_DSE: u32 = 4;
const ID_PCE: u32 = 5;
const ID_FIL: u32 = 6;
const ID_END: u32 = 7;

const MAX_CHANNELS: usize = 8;
const MAX_SFB: usize = 64;
const MAX_WINDOWS: usize = 8;

#[derive(Clone, Copy)]
struct StreamCfg {
    object_type: u8,
    sample_rate: u32,
    channel_config: u16,
}

#[derive(Clone)]
struct IcsInfo {
    seq: u8,
    shape_kbd: bool,
    max_sfb: usize,
    long: bool,
    num_windows: usize,
    num_groups: usize,
    group_starts: [u8; MAX_WINDOWS + 1],
}

impl IcsInfo {
    fn group_windows(&self, group: usize) -> (usize, usize) {
        let start = usize::from(self.group_starts[group]);
        let end = usize::from(self.group_starts[group + 1]);
        (start, end)
    }
}

#[derive(Clone, Copy)]
struct PulseData {
    number: usize,
    start_sfb: usize,
    offsets: [u8; 4],
    amps: [u8; 4],
}

#[derive(Clone, Copy)]
struct TnsFilter {
    length: usize,
    order: usize,
    direction: bool,
    lpc: [f32; 21],
}

#[derive(Clone)]
struct ChannelData {
    info: IcsInfo,
    sfb_cb: [[u8; MAX_SFB]; MAX_WINDOWS],
    gain: [[f32; MAX_SFB]; MAX_WINDOWS],
    coeffs: [f32; 1024],
    pulse: Option<PulseData>,
    tns: Option<Vec<Vec<TnsFilter>>>,
}

struct ChannelState {
    delay: [f32; 1024],
    prev_seq: u8,
    prev_shape_kbd: bool,
    fresh: bool,
}

impl ChannelState {
    fn new() -> Self {
        Self {
            delay: [0.0; 1024],
            prev_seq: ONLY_LONG,
            prev_shape_kbd: false,
            fresh: true,
        }
    }
}

/// Stream-level AAC-LC decoder for ADTS frames and raw access units.
pub struct AacDecoder {
    config: Option<StreamCfg>,
    adts_key: Option<(u8, u32, u16)>,
    channels: Vec<ChannelState>,
    layout_sig: Vec<u8>,
    pending_layout: Option<Vec<u8>>,
    windows: Box<WindowHalves>,
    scratch: FftScratch,
    lcg: u32,
}

impl Default for AacDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl AacDecoder {
    /// A decoder that learns its parameters from ADTS headers.
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: None,
            adts_key: None,
            channels: Vec::new(),
            layout_sig: Vec::new(),
            pending_layout: None,
            windows: Box::new(WindowHalves::new()),
            scratch: FftScratch::new(),
            lcg: 0x1f2e_3d4c,
        }
    }

    /// A decoder pre-configured from an [`AudioSpecificConfig`] (raw blocks).
    /// Object type 5 (explicit SBR) is decoded as its LC core at the signalled
    /// core rate; no SBR reconstruction is performed.
    #[must_use]
    pub fn with_config(cfg: AudioSpecificConfig) -> Self {
        let mut decoder = Self::new();
        let object_type = if cfg.object_type == 5 {
            2
        } else {
            cfg.object_type
        };
        decoder.config = Some(StreamCfg {
            object_type,
            sample_rate: cfg.sample_rate,
            channel_config: cfg.channels,
        });
        decoder
    }

    /// A decoder configured from raw `AudioSpecificConfig` bytes. When the
    /// config's channel configuration is 0 (PCE-defined), a following
    /// program configuration element in the same bytes sets the layout.
    ///
    /// # Errors
    /// `InvalidData` for a malformed config, `Unsupported` for non-LC
    /// object types other than explicit-SBR (5).
    pub fn with_config_bytes(data: &[u8]) -> Result<Self> {
        let mut reader = BitReader::new(data);
        let object_type = crate::read_object_type(&mut reader)?;
        let sf_index = reader.read_bits(4)?;
        let sample_rate = if sf_index == 0x0F {
            reader.read_bits(24)?
        } else {
            sample_rate_for_index(u8::try_from(sf_index).unwrap_or(u8::MAX))
        };
        let channels = u16::try_from(reader.read_bits(4)?).unwrap_or(u16::MAX);
        if sample_rate == 0 {
            return Err(Error::invalid("aac: invalid sampling frequency in config"));
        }
        if object_type != 2 && object_type != 5 {
            return Err(Error::unsupported("aac: only AAC-LC configs are supported"));
        }
        let mut decoder = Self::with_config(AudioSpecificConfig {
            object_type,
            sample_rate,
            channels,
        });
        // Explicit SBR carries its extension rate and the core object type
        // before GASpecificConfig.
        let core_type = if object_type == 5 {
            let ext_index = reader.read_bits(4)?;
            if ext_index == 0x0F {
                if reader.read_bits(24)? == 0 {
                    return Err(Error::invalid("aac: zero explicit-SBR extension rate"));
                }
            } else if ext_index >= 13 {
                return Err(Error::invalid(
                    "aac: reserved extension sampling frequency index",
                ));
            }
            crate::read_object_type(&mut reader)?
        } else {
            object_type
        };
        if core_type != 2 {
            return Err(Error::unsupported("aac: only AAC-LC cores are supported"));
        }
        // GASpecificConfig applies to every LC configuration, PCE or not.
        {
            let frame_length_flag = reader.read_bool()?;
            if frame_length_flag {
                return Err(Error::unsupported(
                    "aac: 960-sample frames are not supported",
                ));
            }
            if reader.read_bool()? {
                reader.skip(14)?; // coreCoderDelay
            }
            let _extension_flag = reader.read_bool()?;
        }
        if channels == 0 {
            let layout = parse_pce(&mut reader)?;
            decoder.pending_layout = Some(layout.clone());
            decoder.layout_sig = layout;
        }
        Ok(decoder)
    }

    fn reset_channels(&mut self) {
        self.channels.clear();
        self.layout_sig.clear();
        self.lcg = 0x1f2e_3d4c;
    }

    /// Decode one packet (an ADTS frame or a bare raw access unit).
    ///
    /// # Errors
    /// `Again` for an empty packet, `InvalidData` for malformed input, and
    /// `Unsupported` for syntax outside AAC-LC (prediction, coupling).
    /// A failed packet leaves the decoder usable for the next packet apart
    /// from any channel state already advanced by partially decoded
    /// elements in the same frame (the standard's error-recovery reality).
    pub fn decode(&mut self, packet: &[u8], pts: Option<i64>) -> Result<DecodedAudio> {
        if is_adts(packet) {
            let header = parse_adts(packet)?;
            let key = (header.object_type, header.sample_rate, header.channels);
            let reconfigure =
                self.adts_key != Some(key) && (self.adts_key.is_some() || self.config.is_none());
            self.adts_key = Some(key);
            if reconfigure {
                self.config = Some(StreamCfg {
                    object_type: header.object_type,
                    sample_rate: header.sample_rate,
                    channel_config: header.channels,
                });
                self.reset_channels();
                self.pending_layout = None;
            }
            return self.decode_adts_body(packet, &header, pts);
        }
        if packet.is_empty() {
            return Err(Error::Again);
        }
        if self.config.is_none() {
            return Err(Error::invalid("aac: stream parameters unknown"));
        }
        let mut reader = BitReader::new(packet);
        self.decode_block(&mut reader, pts)
    }

    fn decode_adts_body(
        &mut self,
        packet: &[u8],
        header: &AdtsHeader,
        pts: Option<i64>,
    ) -> Result<DecodedAudio> {
        let end = header.frame_length.min(packet.len());
        if end < header.header_len {
            return Err(Error::invalid("aac: ADTS frame shorter than its header"));
        }
        let blocks = usize::from(crate::adts_raw_blocks(packet)) + 1;
        if blocks == 1 {
            let data = packet.get(header.header_len..end).unwrap_or(&[]);
            if data.is_empty() {
                return Err(Error::Again);
            }
            let mut reader = BitReader::new(data);
            return self.decode_block(&mut reader, pts);
        }
        if header.header_len == 9 {
            return Err(Error::unsupported(
                "aac: ADTS multiple raw blocks with CRC are not supported",
            ));
        }
        // Unprotected multi-block frames: blocks follow each other byte-aligned.
        let mut reader = BitReader::new(packet.get(header.header_len..end).unwrap_or(&[]));
        let mut combined: Option<DecodedAudio> = None;
        for _ in 0..blocks {
            let frame = self.decode_block(&mut reader, pts)?;
            reader.byte_align();
            match combined.as_mut() {
                Some(existing) => existing.samples.extend_from_slice(&frame.samples),
                None => combined = Some(frame),
            }
        }
        combined.ok_or(Error::Again)
    }

    fn ensure_channel(&mut self, index: usize) -> Result<()> {
        if index >= MAX_CHANNELS {
            return Err(Error::invalid("aac: too many channels in frame"));
        }
        while self.channels.len() <= index {
            self.channels.push(ChannelState::new());
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_lines,
        clippy::needless_range_loop,
        reason = "one-pass element loop over group/band-indexed tables"
    )]
    fn decode_block(&mut self, reader: &mut BitReader, pts: Option<i64>) -> Result<DecodedAudio> {
        let cfg = self
            .config
            .ok_or_else(|| Error::invalid("aac: stream parameters unknown"))?;
        if cfg.object_type != 2 {
            return Err(Error::unsupported(
                "aac: only AAC-LC object type is supported",
            ));
        }
        let sf_index = sf_index_for_rate(cfg.sample_rate)
            .ok_or_else(|| Error::invalid("aac: non-standard sample rate"))?;
        let mut planes: Vec<Vec<f32>> = Vec::new();
        let mut audio_ids: Vec<u8> = Vec::new();
        let mut cur_ch = 0_usize;
        let mut saw_end = false;
        loop {
            if reader.remaining_bits() < 3 {
                break;
            }
            let id = reader.read_bits(3)?;
            match id {
                ID_END => {
                    saw_end = true;
                    break;
                }
                x if x == ID_SCE || x == ID_LFE => {
                    reader.skip(4)?;
                    self.ensure_channel(cur_ch)?;
                    let data = self.decode_ics(reader, cur_ch, None, sf_index)?;
                    planes.push(self.synth_channel(cur_ch, &data, sf_index)?);
                    audio_ids.push(u8::try_from(id).unwrap_or(u8::MAX));
                    cur_ch += 1;
                }
                ID_CPE => {
                    reader.skip(4)?;
                    self.ensure_channel(cur_ch + 1)?;
                    let common = reader.read_bool()?;
                    let (common_info, ms_used) = if common {
                        let info = self.read_ics_info(reader, cur_ch, sf_index)?;
                        let msp = reader.read_bits(2)?;
                        if msp == 3 {
                            return Err(Error::invalid("aac: ms_mask_present=3 is reserved"));
                        }
                        let mut used = [[false; MAX_SFB]; MAX_WINDOWS];
                        if msp == 2 {
                            for slot in used.iter_mut().take(info.num_groups) {
                                slot[..info.max_sfb].fill(true);
                            }
                        } else if msp == 1 {
                            for g in 0..info.num_groups {
                                for sfb in 0..info.max_sfb {
                                    used[g][sfb] = reader.read_bool()?;
                                }
                            }
                        }
                        (Some(info), used)
                    } else {
                        (None, [[false; MAX_SFB]; MAX_WINDOWS])
                    };
                    let mut left =
                        self.decode_ics(reader, cur_ch, common_info.clone(), sf_index)?;
                    let mut right =
                        self.decode_ics(reader, cur_ch + 1, common_info.clone(), sf_index)?;
                    if let Some(info) = &common_info {
                        apply_joint_stereo(&mut left, &mut right, info, &ms_used, sf_index);
                    }
                    planes.push(self.synth_channel(cur_ch, &left, sf_index)?);
                    planes.push(self.synth_channel(cur_ch + 1, &right, sf_index)?);
                    audio_ids.push(1);
                    cur_ch += 2;
                }
                2 => {
                    return Err(Error::unsupported(
                        "aac: coupling channel elements are not supported",
                    ));
                }
                ID_DSE => {
                    reader.skip(4)?;
                    let align = reader.read_bool()?;
                    let mut count = usize::try_from(reader.read_bits(8)?).unwrap_or(0);
                    if count == 255 {
                        count += usize::try_from(reader.read_bits(8)?).unwrap_or(0);
                    }
                    if align {
                        reader.byte_align();
                    }
                    reader.skip(u32::try_from(count.saturating_mul(8)).unwrap_or(u32::MAX))?;
                }
                ID_PCE => {
                    let layout = parse_pce(reader)?;
                    if cfg.channel_config == 0 {
                        if !self.layout_sig.is_empty() && self.layout_sig != layout {
                            self.reset_channels();
                        }
                        self.layout_sig.clone_from(&layout);
                        self.pending_layout = Some(layout);
                    }
                }
                ID_FIL => {
                    let mut count = usize::try_from(reader.read_bits(4)?).unwrap_or(0);
                    if count == 15 {
                        count += usize::try_from(reader.read_bits(8)?).unwrap_or(0);
                        count = count.saturating_sub(1);
                    }
                    if count > 0 {
                        // Extension type (4 bits) names the payload, e.g.
                        // SBR data. The payload (including any CRC) is
                        // skipped per the fill count; SBR is not decoded.
                        reader.skip(4)?;
                        let payload_bits =
                            count.saturating_sub(1).saturating_mul(8).saturating_add(4);
                        reader.skip(u32::try_from(payload_bits).unwrap_or(u32::MAX))?;
                    }
                }
                _ => return Err(Error::invalid("aac: invalid syntax element id")),
            }
            if cur_ch > MAX_CHANNELS {
                return Err(Error::invalid("aac: too many channels in frame"));
            }
        }
        if planes.is_empty() {
            return Err(Error::Again);
        }
        if !saw_end {
            return Err(Error::invalid("aac: raw data block ended before ID_END"));
        }
        let expected: &[u8] = if cfg.channel_config != 0 {
            expected_layout(cfg.channel_config)
        } else if let Some(layout) = &self.pending_layout {
            layout.as_slice()
        } else {
            &[]
        };
        if !expected.is_empty() && expected != audio_ids.as_slice() {
            return Err(Error::invalid(
                "aac: frame elements do not match channel configuration",
            ));
        }
        let channels = u16::try_from(planes.len()).unwrap_or(u16::MAX);
        // Elements arrive in MPEG order (centre, front pair, back pairs, LFE),
        // while callers and WAV/FFmpeg consumers expect the WAVE channel mask
        // order (FL, FR, FC, LFE, BL, BR, ...). For the standard channel
        // configurations, emit planes in that positional order; PCE-defined
        // layouts keep their signalled element order.
        let order: Vec<usize> = wave_order(cfg.channel_config)
            .filter(|map| map.len() == planes.len())
            .map_or_else(|| (0..planes.len()).collect(), <[usize]>::to_vec);
        let mut samples: Vec<f32> = Vec::new();
        samples
            .try_reserve_exact(planes.len().saturating_mul(1024))
            .map_err(|_| Error::invalid("aac: allocation failure for decoded PCM"))?;
        for frame in 0..1024 {
            for &src in &order {
                samples.push(
                    planes
                        .get(src)
                        .and_then(|plane| plane.get(frame))
                        .copied()
                        .unwrap_or(0.0),
                );
            }
        }
        Ok(DecodedAudio {
            sample_rate: cfg.sample_rate,
            channels,
            samples,
            pts,
        })
    }

    fn read_ics_info(
        &self,
        reader: &mut BitReader,
        ch_idx: usize,
        sf_index: u8,
    ) -> Result<IcsInfo> {
        let (prev_seq, prev_fresh) = self
            .channels
            .get(ch_idx)
            .map_or((ONLY_LONG, true), |s| (s.prev_seq, s.fresh));
        if reader.read_bool()? {
            return Err(Error::invalid("aac: ics reserved bit set"));
        }
        let seq = u8::try_from(reader.read_bits(2)?).unwrap_or(u8::MAX);
        if !prev_fresh {
            let valid = matches!(
                (prev_seq, seq),
                (ONLY_LONG | LONG_STOP, ONLY_LONG | LONG_START)
                    | (LONG_START | EIGHT_SHORT, EIGHT_SHORT | LONG_STOP)
            );
            if !valid {
                return Err(Error::invalid("aac: invalid window sequence transition"));
            }
        }
        let shape_kbd = reader.read_bool()?;
        let mut info = IcsInfo {
            seq,
            shape_kbd,
            max_sfb: 0,
            long: seq != EIGHT_SHORT,
            num_windows: 1,
            num_groups: 1,
            group_starts: [0; MAX_WINDOWS + 1],
        };
        if seq == EIGHT_SHORT {
            info.num_windows = 8;
            info.max_sfb = usize::try_from(reader.read_bits(4)?).unwrap_or(usize::MAX);
            let mut starts = [0_u8; MAX_WINDOWS + 1];
            let mut groups = 1_usize;
            starts[0] = 0;
            for w in 1..MAX_WINDOWS {
                let grouped = reader.read_bool()?;
                if !grouped {
                    starts[groups] = u8::try_from(w).unwrap_or(u8::MAX);
                    groups += 1;
                }
            }
            starts[groups] = u8::try_from(MAX_WINDOWS).unwrap_or(u8::MAX);
            info.group_starts = starts;
            info.num_groups = groups;
        } else {
            info.max_sfb = usize::try_from(reader.read_bits(6)?).unwrap_or(usize::MAX);
            if reader.read_bool()? {
                return Err(Error::unsupported(
                    "aac: predictor/LTP data in AAC-LC is not supported",
                ));
            }
            info.group_starts[1] = 1;
        }
        let bands = swb_offsets(info.long, sf_index);
        if info.max_sfb > bands.len().saturating_sub(1) {
            return Err(Error::invalid("aac: max_sfb exceeds band table"));
        }
        Ok(info)
    }

    #[allow(
        clippy::too_many_lines,
        clippy::needless_range_loop,
        reason = "one-pass ICS decode over group/band-indexed tables"
    )]
    fn decode_ics(
        &mut self,
        reader: &mut BitReader,
        ch_idx: usize,
        common_info: Option<IcsInfo>,
        sf_index: u8,
    ) -> Result<ChannelData> {
        let global_gain = reader.read_bits(8)?;
        let info = match common_info {
            Some(info) => info,
            None => self.read_ics_info(reader, ch_idx, sf_index)?,
        };
        let bands = swb_offsets(info.long, sf_index);
        let mut data = ChannelData {
            info: info.clone(),
            sfb_cb: [[0; MAX_SFB]; MAX_WINDOWS],
            gain: [[0.0; MAX_SFB]; MAX_WINDOWS],
            coeffs: [0.0; 1024],
            pulse: None,
            tns: None,
        };
        // Section data.
        let sect_bits = if info.long { 5 } else { 3 };
        let sect_esc = (1_u32 << sect_bits) - 1;
        for g in 0..info.num_groups {
            let mut k = 0_usize;
            let mut sections = 0_usize;
            while k < info.max_sfb {
                if sections >= MAX_SFB {
                    return Err(Error::invalid("aac: too many sections"));
                }
                let cb = u8::try_from(reader.read_bits(4)?).unwrap_or(u8::MAX);
                if cb == RESERVED_HCB {
                    return Err(Error::invalid("aac: reserved spectral codebook 12"));
                }
                let mut sect_len = 0_usize;
                loop {
                    let incr = usize::try_from(reader.read_bits(sect_bits)?).unwrap_or(0);
                    sect_len = sect_len.saturating_add(incr);
                    if u32::try_from(incr).unwrap_or(u32::MAX) < sect_esc {
                        break;
                    }
                    if sect_len > info.max_sfb {
                        return Err(Error::invalid("aac: section length exceeds max_sfb"));
                    }
                }
                if k + sect_len > info.max_sfb {
                    return Err(Error::invalid("aac: section length exceeds max_sfb"));
                }
                for sfb in k..k + sect_len {
                    data.sfb_cb[g][sfb] = cb;
                }
                k += sect_len;
                sections += 1;
            }
        }
        // Scalefactors: three cumulative tracks (normal, noise, intensity).
        let mut normal = i32::try_from(global_gain).unwrap_or(0);
        let mut noise = normal + 10;
        let mut intensity: i32 = 155;
        let mut noise_first = true;
        for g in 0..info.num_groups {
            for sfb in 0..info.max_sfb {
                let cb = data.sfb_cb[g][sfb];
                let gain = if cb == ZERO_HCB {
                    0.0
                } else if cb == INTENSITY_HCB || cb == INTENSITY_HCB2 {
                    intensity += i32::try_from(decode_scalefactor(reader)?).unwrap_or(0) - 60;
                    let idx = checked_sf_index(intensity)?;
                    self.windows.intensity_gain[idx]
                } else if cb == NOISE_HCB {
                    if noise_first {
                        noise_first = false;
                        noise += i32::try_from(reader.read_bits(9)?).unwrap_or(0) - 256;
                    } else {
                        noise += i32::try_from(decode_scalefactor(reader)?).unwrap_or(0) - 60;
                    }
                    let idx = checked_sf_index(noise)?;
                    self.windows.normal_gain[idx]
                } else {
                    normal += i32::try_from(decode_scalefactor(reader)?).unwrap_or(0) - 60;
                    let idx = checked_sf_index(normal)?;
                    self.windows.normal_gain[idx]
                };
                data.gain[g][sfb] = gain;
            }
        }
        // Pulse data (offset/amp pairs interleaved).
        if reader.read_bool()? {
            if !info.long {
                return Err(Error::invalid("aac: pulse data with short windows"));
            }
            let number = usize::try_from(reader.read_bits(2)?).unwrap_or(0) + 1;
            let start_sfb = usize::try_from(reader.read_bits(6)?).unwrap_or(usize::MAX);
            if start_sfb >= bands.len().saturating_sub(1) {
                return Err(Error::invalid("aac: pulse start band out of range"));
            }
            let mut pulse = PulseData {
                number,
                start_sfb,
                offsets: [0; 4],
                amps: [0; 4],
            };
            for p in 0..number {
                pulse.offsets[p] = u8::try_from(reader.read_bits(5)?).unwrap_or(u8::MAX);
                pulse.amps[p] = u8::try_from(reader.read_bits(4)?).unwrap_or(u8::MAX);
            }
            data.pulse = Some(pulse);
        }
        // Temporal noise shaping.
        if reader.read_bool()? {
            data.tns = Some(read_tns(reader, &info, sf_index)?);
        }
        // Gain control data must be absent in AAC-LC.
        if reader.read_bool()? {
            return Err(Error::invalid(
                "aac: gain control data present in LC stream",
            ));
        }
        // Spectral data.
        for g in 0..info.num_groups {
            let (w_start, w_end) = info.group_windows(g);
            for sfb in 0..info.max_sfb {
                let cb = data.sfb_cb[g][sfb];
                let gain = data.gain[g][sfb];
                if cb == ZERO_HCB || cb == INTENSITY_HCB || cb == INTENSITY_HCB2 {
                    continue;
                }
                let start = usize::from(bands[sfb]);
                let end = usize::from(bands[sfb + 1]);
                for w in w_start..w_end {
                    let base = w * 128;
                    decode_spectrum_band(
                        reader,
                        &mut data.coeffs,
                        base + start,
                        base + end,
                        cb,
                        gain,
                        &mut self.lcg,
                    )?;
                }
            }
        }
        // Pulse data adjusts quantized spectral coefficients: apply it before
        // joint stereo (M/S, intensity, PNS) and only to coded bands.
        if let Some(pulse) = &data.pulse {
            apply_pulse(
                &mut data.coeffs,
                pulse,
                bands,
                &data.gain[0],
                &data.sfb_cb[0],
            );
        }
        Ok(data)
    }

    fn synth_channel(
        &mut self,
        ch_idx: usize,
        data: &ChannelData,
        sf_index: u8,
    ) -> Result<Vec<f32>> {
        let mut coeffs = data.coeffs;
        let bands = swb_offsets(data.info.long, sf_index);
        if let Some(tns) = &data.tns {
            apply_tns(&mut coeffs, tns, &data.info, bands, sf_index);
        }
        let (prev_seq, prev_kbd) = self
            .channels
            .get(ch_idx)
            .map_or((ONLY_LONG, false), |s| (s.prev_seq, s.prev_shape_kbd));
        let _ = prev_seq;
        let lh = *self.windows.long_half(data.info.shape_kbd);
        let sh = *self.windows.short_half(data.info.shape_kbd);
        let plh = *self.windows.long_half(prev_kbd);
        let psh = *self.windows.short_half(prev_kbd);
        let mut out = vec![0.0_f32; 1024];
        let info = &data.info;
        match info.seq {
            ONLY_LONG | LONG_START => {
                let mut y = vec![0.0_f32; 2048];
                imdct(&coeffs, &mut y, &mut self.scratch)?;
                let state = &mut self.channels[ch_idx];
                for i in 0..1024 {
                    out[i] = state.delay[i] + y[i] * plh[i];
                }
                if info.seq == ONLY_LONG {
                    for i in 0..1024 {
                        state.delay[i] = y[1024 + i] * lh[1023 - i];
                    }
                } else {
                    state.delay[..448].copy_from_slice(&y[1024..1472]);
                    for i in 448..576 {
                        state.delay[i] = y[1024 + i] * sh[127 - (i - 448)];
                    }
                    state.delay[576..].fill(0.0);
                }
            }
            LONG_STOP => {
                let mut y = vec![0.0_f32; 2048];
                imdct(&coeffs, &mut y, &mut self.scratch)?;
                let state = &mut self.channels[ch_idx];
                out[..448].copy_from_slice(&state.delay[..448]);
                for i in 448..576 {
                    out[i] = state.delay[i] + y[i] * psh[i - 448];
                }
                for i in 576..1024 {
                    out[i] = state.delay[i] + y[i];
                }
                for i in 0..1024 {
                    state.delay[i] = y[1024 + i] * lh[1023 - i];
                }
            }
            EIGHT_SHORT => {
                let mut buf = [0.0_f32; 1152];
                let mut seg_time = [0.0_f32; 256];
                for w in 0..8 {
                    let seg = coeffs[w * 128..(w + 1) * 128].to_vec();
                    imdct(&seg, &mut seg_time, &mut self.scratch)?;
                    let rise = if w == 0 { &psh } else { &sh };
                    for i in 0..128 {
                        buf[w * 128 + i] += seg_time[i] * rise[i];
                        buf[w * 128 + 128 + i] += seg_time[128 + i] * sh[127 - i];
                    }
                }
                let state = &mut self.channels[ch_idx];
                out[..448].copy_from_slice(&state.delay[..448]);
                for i in 448..1024 {
                    out[i] = state.delay[i] + buf[i - 448];
                }
                state.delay[..576].copy_from_slice(&buf[576..1152]);
                state.delay[576..].fill(0.0);
            }
            _ => return Err(Error::invalid("aac: invalid window sequence")),
        }
        if let Some(state) = self.channels.get_mut(ch_idx) {
            state.prev_seq = info.seq;
            state.prev_shape_kbd = info.shape_kbd;
            state.fresh = false;
        }
        Ok(out)
    }
}

fn checked_sf_index(value: i32) -> Result<usize> {
    usize::try_from(value)
        .ok()
        .filter(|&v| v < 256)
        .ok_or_else(|| Error::invalid("aac: scalefactor out of range"))
}

fn expected_layout(channel_config: u16) -> &'static [u8] {
    match channel_config {
        1 => &[0],
        2 => &[1],
        3 => &[0, 1],
        4 => &[0, 1, 0],
        5 => &[0, 1, 1],
        6 => &[0, 1, 1, 3],
        7 => &[0, 1, 1, 1, 3],
        _ => &[],
    }
}

/// Output channel order (WAVE/FFmpeg channel-mask order) as source-plane indices
/// for each standard `channelConfiguration` (ISO/IEC 14496-3 Table 1.19).
///
/// Elements arrive as centre, front pair, back pairs, LFE, but WAV and `FFmpeg`
/// consumers expect FL, FR, FC, LFE, BL, BR. Mono and stereo are already in
/// order, and configuration 7 is left in element order because its two back
/// pairs have no unambiguous WAVE position without `FFmpeg`'s sniffing heuristic.
fn wave_order(channel_config: u16) -> Option<&'static [usize]> {
    match channel_config {
        3 => Some(&[1, 2, 0]),
        4 => Some(&[1, 2, 0, 3]),
        5 => Some(&[1, 2, 0, 3, 4]),
        6 => Some(&[1, 2, 0, 5, 3, 4]),
        _ => None,
    }
}

/// Program configuration element: returns element ids (0 SCE, 1 CPE, 3 LFE)
/// in stream order and byte-aligns the reader.
///
/// Field order follows ISO/IEC 14496-3 `program_config_element()`: tag,
/// object type, sampling index, element counts, mixdown flags, the front/side/
/// back element lists, LFE tags, associated-data tags, coupling-channel entries,
/// byte alignment, then the 8-bit comment length and its payload.
fn parse_pce(reader: &mut BitReader) -> Result<Vec<u8>> {
    reader.skip(4)?; // element_instance_tag
    let _profile = reader.read_bits(2)?;
    let _sf_index = reader.read_bits(4)?;
    let num_front = usize::try_from(reader.read_bits(4)?).unwrap_or(0);
    let num_side = usize::try_from(reader.read_bits(4)?).unwrap_or(0);
    let num_back = usize::try_from(reader.read_bits(4)?).unwrap_or(0);
    let num_lfe = usize::try_from(reader.read_bits(2)?).unwrap_or(0);
    let num_assoc = usize::try_from(reader.read_bits(3)?).unwrap_or(0);
    let num_cc = usize::try_from(reader.read_bits(4)?).unwrap_or(0);
    if reader.read_bool()? {
        reader.skip(4)?; // mono_mixdown_element_number
    }
    if reader.read_bool()? {
        reader.skip(4)?; // stereo_mixdown_element_number
    }
    if reader.read_bool()? {
        reader.skip(2)?; // matrix_mixdown_idx
        reader.skip(1)?; // pseudo_surround_enable
    }
    let mut ids: Vec<u8> = Vec::new();
    for _ in 0..num_front + num_side + num_back {
        let is_cpe = reader.read_bool()?;
        reader.skip(4)?; // element tag select
        ids.push(u8::from(is_cpe));
    }
    for _ in 0..num_lfe {
        reader.skip(4)?; // lfe_element_tag_select
        ids.push(3);
    }
    for _ in 0..num_assoc {
        reader.skip(4)?; // assoc_data_element_tag_select
    }
    for _ in 0..num_cc {
        reader.skip(1)?; // cc_element_is_ind_sw
        reader.skip(4)?; // valid_cc_element_tag_select
    }
    reader.byte_align();
    let comment_bytes = usize::try_from(reader.read_bits(8)?).unwrap_or(0);
    reader.skip(u32::try_from(comment_bytes.saturating_mul(8)).unwrap_or(u32::MAX))?;
    if ids.len() > MAX_CHANNELS {
        return Err(Error::invalid("aac: PCE declares too many elements"));
    }
    Ok(ids)
}

fn lcg_next(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *state
}

fn decode_noise(dst: &mut [f32], gain: f32, lcg: &mut u32) {
    let mut energy = 0.0_f32;
    for sample in dst.iter_mut() {
        let top = i32::try_from((lcg_next(lcg) >> 16) & 0xFFFF).unwrap_or(0);
        let value = if top >= 0x8000 { top - 0x1_0000 } else { top } as f32;
        *sample = value;
        energy += value * value;
    }
    if energy <= 0.0 {
        return;
    }
    let scale = gain / energy.sqrt();
    for sample in dst.iter_mut() {
        *sample *= scale;
    }
}

fn sign_bit(reader: &mut BitReader) -> Result<f32> {
    Ok(if reader.read_bit()? == 1 { -1.0 } else { 1.0 })
}

fn read_escape(reader: &mut BitReader) -> Result<u32> {
    let mut n: u32 = 0;
    loop {
        if reader.read_bit()? == 0 {
            break;
        }
        n += 1;
        if n >= 9 {
            return Err(Error::invalid("aac: escape word too long"));
        }
    }
    let word = (1_u32 << (n + 4)) + reader.read_bits(n + 4)?;
    Ok(word)
}

fn apply_pulse(
    coeffs: &mut [f32; 1024],
    pulse: &PulseData,
    bands: &[u16],
    gains: &[f32; MAX_SFB],
    sfb_cb: &[u8; MAX_SFB],
) {
    if pulse.start_sfb >= bands.len().saturating_sub(1) {
        return;
    }
    let mut k = usize::from(bands[pulse.start_sfb]);
    let mut band = pulse.start_sfb;
    for p in 0..pulse.number {
        k = k.saturating_add(usize::from(pulse.offsets[p]));
        if k >= 1024 {
            return;
        }
        while band + 1 < bands.len() && usize::from(bands[band + 1]) <= k {
            band += 1;
        }
        if band >= MAX_SFB {
            return;
        }
        // Pulse data belongs to quantized spectral bands only: noise and
        // intensity bands carry no spectral coefficients to adjust.
        if matches!(
            sfb_cb[band],
            ZERO_HCB | NOISE_HCB | INTENSITY_HCB | INTENSITY_HCB2
        ) {
            continue;
        }
        let scale = gains[band];
        if scale == 0.0 {
            continue;
        }
        let coeff = coeffs[k];
        let mut q = if coeff == 0.0 {
            0.0
        } else {
            coeff.signum() * (coeff.abs() / scale).powf(0.75)
        };
        #[allow(clippy::cast_precision_loss, reason = "pulse amp is a 4-bit value")]
        let amp = f32::from(pulse.amps[p]);
        if q > 0.0 {
            q += amp;
        } else {
            q -= amp;
        }
        coeffs[k] = q.signum() * q.abs().powf(4.0 / 3.0) * scale;
    }
}

fn apply_tns(
    coeffs: &mut [f32; 1024],
    tns: &[Vec<TnsFilter>],
    info: &IcsInfo,
    bands: &[u16],
    sf_index: u8,
) {
    let max_bands = if info.long {
        TNS_MAX_LONG_BANDS[usize::from(sf_index)]
    } else {
        TNS_MAX_SHORT_BANDS[usize::from(sf_index)]
    }
    .min(info.max_sfb);
    for (w, filters) in tns.iter().enumerate() {
        let mut bottom = bands.len() - 1;
        for filter in filters {
            let top = bottom;
            bottom = top.saturating_sub(filter.length);
            if filter.order == 0 {
                continue;
            }
            let start = w * 128 + usize::from(bands[bottom.min(max_bands)]);
            let end = w * 128 + usize::from(bands[top.min(max_bands)]);
            if end <= start {
                continue;
            }
            if filter.direction {
                for (m, i) in (start..end).rev().enumerate() {
                    let mut acc = coeffs[i];
                    for j in 0..filter.order.min(m) {
                        acc -= coeffs[i + j + 1] * filter.lpc[j];
                    }
                    coeffs[i] = acc;
                }
            } else {
                for (m, i) in (start..end).enumerate() {
                    let mut acc = coeffs[i];
                    for j in 0..filter.order.min(m) {
                        acc -= coeffs[i - j - 1] * filter.lpc[j];
                    }
                    coeffs[i] = acc;
                }
            }
        }
    }
}

fn apply_joint_stereo(
    left: &mut ChannelData,
    right: &mut ChannelData,
    info: &IcsInfo,
    ms_used: &[[bool; MAX_SFB]; MAX_WINDOWS],
    sf_index: u8,
) {
    let bands = swb_offsets(info.long, sf_index);
    for g in 0..info.num_groups {
        let (w_start, w_end) = info.group_windows(g);
        for sfb in 0..info.max_sfb {
            let cb_right = right.sfb_cb[g][sfb];
            let cb_left = left.sfb_cb[g][sfb];
            let is_intensity = cb_right == INTENSITY_HCB || cb_right == INTENSITY_HCB2;
            let is_noise = cb_left == NOISE_HCB || cb_right == NOISE_HCB;
            if !is_intensity && (is_noise || !ms_used[g][sfb]) {
                continue;
            }
            let start = usize::from(bands[sfb]);
            let end = usize::from(bands[sfb + 1]);
            for w in w_start..w_end {
                let base = w * 128;
                if is_intensity {
                    let dir = if cb_right == INTENSITY_HCB { 1.0 } else { -1.0 };
                    let scale = dir * right.gain[g][sfb];
                    let invert = if ms_used[g][sfb] { -scale } else { scale };
                    for idx in base + start..base + end {
                        right.coeffs[idx] = invert * left.coeffs[idx];
                    }
                } else {
                    for idx in base + start..base + end {
                        let (m, s) = (left.coeffs[idx], right.coeffs[idx]);
                        left.coeffs[idx] = m + s;
                        right.coeffs[idx] = m - s;
                    }
                }
            }
        }
    }
}

fn read_tns(reader: &mut BitReader, info: &IcsInfo, sf_index: u8) -> Result<Vec<Vec<TnsFilter>>> {
    let _ = sf_index;
    let max_order = if info.long { 12 } else { 7 };
    let mut windows: Vec<Vec<TnsFilter>> = Vec::new();
    for _ in 0..info.num_windows {
        let n_filt = usize::try_from(reader.read_bits(if info.long { 2 } else { 1 })?).unwrap_or(0);
        let coef_res = if n_filt > 0 {
            reader.read_bool()?
        } else {
            false
        };
        let mut filters: Vec<TnsFilter> = Vec::new();
        for _ in 0..n_filt {
            let length =
                usize::try_from(reader.read_bits(if info.long { 6 } else { 4 })?).unwrap_or(0);
            let order =
                usize::try_from(reader.read_bits(if info.long { 5 } else { 3 })?).unwrap_or(0);
            if order > max_order {
                return Err(Error::invalid("aac: TNS filter order exceeds LC maximum"));
            }
            let mut filter = TnsFilter {
                length,
                order,
                direction: false,
                lpc: [0.0; 21],
            };
            if order > 0 {
                filter.direction = reader.read_bool()?;
                let coef_compress = reader.read_bool()?;
                let mut res_bits: u32 = if coef_res { 4 } else { 3 };
                if coef_compress {
                    res_bits -= 1;
                }
                let base: f32 = if coef_res { 8.0 } else { 4.0 };
                let iqfac = (base - 0.5) / (std::f32::consts::FRAC_PI_2);
                let iqfac_m = (base + 0.5) / (std::f32::consts::FRAC_PI_2);
                let sign_bit = 1_u32 << (res_bits - 1);
                let mut tmp = [0.0_f32; 21];
                for slot in tmp.iter_mut().take(order) {
                    let raw = reader.read_bits(res_bits)?;
                    let signed = if raw & sign_bit != 0 {
                        i32::try_from(raw).unwrap_or(0) - (1_i32 << res_bits)
                    } else {
                        i32::try_from(raw).unwrap_or(0)
                    };
                    #[allow(clippy::cast_precision_loss, reason = "TNS coefficient is a few bits")]
                    let c = signed as f32;
                    *slot = (c / if c >= 0.0 { iqfac } else { iqfac_m }).sin();
                }
                // Step-up Levinson recursion (spec section 4.6.9.2).
                let mut coef = [0.0_f32; 21];
                for m in 1..=order {
                    let mut b = [0.0_f32; 21];
                    for i in 1..m {
                        b[i] = coef[i - 1] + tmp[m - 1] * coef[m - i - 1];
                    }
                    coef[..m - 1].copy_from_slice(&b[1..m]);
                    coef[m - 1] = tmp[m - 1];
                }
                filter.lpc = coef;
            }
            filters.push(filter);
        }
        windows.push(filters);
    }
    Ok(windows)
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "spectrum band decode needs the reader, coefficient slice bounds, codebook, gain and PNS state; per-codebook arms are clearer unsplit"
)]
fn decode_spectrum_band(
    reader: &mut BitReader,
    coeffs: &mut [f32; 1024],
    start: usize,
    end: usize,
    cb: u8,
    gain: f32,
    lcg: &mut u32,
) -> Result<()> {
    match cb {
        NOISE_HCB => {
            decode_noise(&mut coeffs[start..end], gain, lcg);
            Ok(())
        }
        1 | 2 => {
            let mut i = start;
            while i + 4 <= end {
                let index = decode_spectral_index(reader, cb)?;
                let values = quad_signed(index);
                for (t, &q) in values.iter().enumerate() {
                    #[allow(
                        clippy::cast_precision_loss,
                        reason = "quantized values are -1, 0 or 1"
                    )]
                    let v = q as f32;
                    coeffs[i + t] = v * gain;
                }
                i += 4;
            }
            if i != end {
                return Err(Error::invalid("aac: band width not a multiple of four"));
            }
            Ok(())
        }
        3 | 4 => {
            let mut i = start;
            while i + 4 <= end {
                let index = decode_spectral_index(reader, cb)?;
                let mags = quad_magnitudes(index);
                for (t, &mag) in mags.iter().enumerate() {
                    if mag != 0 {
                        let sign = sign_bit(reader)?;
                        coeffs[i + t] = sign * pow43(mag) * gain;
                    }
                }
                i += 4;
            }
            if i != end {
                return Err(Error::invalid("aac: band width not a multiple of four"));
            }
            Ok(())
        }
        5 | 6 => {
            let mut i = start;
            while i + 2 <= end {
                let index = decode_spectral_index(reader, cb)?;
                let values = pair_signed(index);
                for (t, &q) in values.iter().enumerate() {
                    let mag = pow43(q.unsigned_abs());
                    let signed = if q < 0 { -mag } else { mag };
                    coeffs[i + t] = signed * gain;
                }
                i += 2;
            }
            if i != end {
                return Err(Error::invalid("aac: band width not a multiple of two"));
            }
            Ok(())
        }
        7..=10 => {
            let modulo = if cb <= 8 { 8 } else { 13 };
            let mut i = start;
            while i + 2 <= end {
                let index = decode_spectral_index(reader, cb)?;
                let mags = pair_magnitudes(index, modulo);
                let mut values = [0.0_f32; 2];
                for (t, &mag) in mags.iter().enumerate() {
                    if mag != 0 {
                        values[t] = sign_bit(reader)? * pow43(mag) * gain;
                    }
                }
                coeffs[i] = values[0];
                coeffs[i + 1] = values[1];
                i += 2;
            }
            if i != end {
                return Err(Error::invalid("aac: band width not a multiple of two"));
            }
            Ok(())
        }
        11 => {
            let mut i = start;
            while i + 2 <= end {
                let index = decode_spectral_index(reader, cb)?;
                let mags = pair_magnitudes(index, 17);
                let sign_a = if mags[0] != 0 { sign_bit(reader)? } else { 1.0 };
                let sign_b = if mags[1] != 0 { sign_bit(reader)? } else { 1.0 };
                let mag_a = if mags[0] == 16 {
                    read_escape(reader)?
                } else {
                    mags[0]
                };
                let mag_b = if mags[1] == 16 {
                    read_escape(reader)?
                } else {
                    mags[1]
                };
                coeffs[i] = sign_a * pow43(mag_a) * gain;
                coeffs[i + 1] = sign_b * pow43(mag_b) * gain;
                i += 2;
            }
            if i != end {
                return Err(Error::invalid("aac: band width not a multiple of two"));
            }
            Ok(())
        }
        _ => Err(Error::invalid("aac: unsupported spectral codebook in band")),
    }
}

#[cfg(test)]
mod tests {
    use super::parse_pce;
    use crate::bits::{BitReader, BitWriter};

    fn pce_bytes(
        front: &[(bool, u8)],
        back: &[(bool, u8)],
        lfe: u8,
    ) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let mut w = BitWriter::with_capacity(16)?;
        w.write_bits(0, 4)?; // element_instance_tag
        w.write_bits(1, 2)?; // profile (AAC-LC)
        w.write_bits(4, 4)?; // sampling frequency index
        w.write_bits(u32::try_from(front.len())?, 4)?;
        w.write_bits(0, 4)?; // side
        w.write_bits(u32::try_from(back.len())?, 4)?;
        w.write_bits(u32::from(lfe), 2)?;
        w.write_bits(0, 3)?; // associated data
        w.write_bits(0, 4)?; // coupling channels
        w.write_bool(false)?; // mono mixdown
        w.write_bool(false)?; // stereo mixdown
        w.write_bool(false)?; // matrix mixdown
        for &(cpe, tag) in front.iter().chain(back) {
            w.write_bool(cpe)?;
            w.write_bits(u32::from(tag), 4)?;
        }
        for tag in 0..lfe {
            w.write_bits(u32::from(tag), 4)?;
        }
        while w.bit_len() % 8 != 0 {
            w.write_bool(false)?;
        }
        w.write_bits(0, 8)?; // comment_field_bytes
        Ok(w.into_bytes())
    }

    fn explicit_sbr_bytes(ext_index: u8) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let mut w = BitWriter::with_capacity(8)?;
        w.write_bits(5, 5)?; // explicit SBR
        w.write_bits(7, 4)?; // core rate 22050
        w.write_bits(2, 4)?; // stereo
        w.write_bits(u32::from(ext_index), 4)?; // extension rate index
        if ext_index == 0x0F {
            w.write_bits(44_100, 24)?; // explicit extension rate
        }
        w.write_bits(2, 5)?; // inner object type: AAC-LC
        w.write_bool(false)?; // frameLengthFlag
        w.write_bool(false)?; // dependsOnCoreCoder
        w.write_bool(false)?; // extensionFlag
        Ok(w.into_bytes())
    }

    #[test]
    fn explicit_sbr_config_keeps_core_rate() -> Result<(), Box<dyn std::error::Error>> {
        let bytes = explicit_sbr_bytes(4)?;
        let decoder = super::AacDecoder::with_config_bytes(&bytes)?;
        let cfg = decoder.config.ok_or("missing config")?;
        assert_eq!(cfg.sample_rate, 22_050);
        assert_eq!(cfg.object_type, 2);
        Ok(())
    }

    #[test]
    fn explicit_sbr_config_rejects_reserved_extension_rate()
    -> Result<(), Box<dyn std::error::Error>> {
        for ext_index in [13_u8, 14] {
            let bytes = explicit_sbr_bytes(ext_index)?;
            assert!(matches!(
                super::AacDecoder::with_config_bytes(&bytes),
                Err(crate::Error::InvalidData(_))
            ));
        }
        Ok(())
    }

    #[test]
    fn pce_reads_spec_field_order() -> Result<(), Box<dyn std::error::Error>> {
        let bytes = pce_bytes(&[(true, 0)], &[(false, 1)], 1)?;
        let mut reader = BitReader::new(&bytes);
        assert_eq!(parse_pce(&mut reader)?, vec![1, 0, 3]);
        Ok(())
    }
}
