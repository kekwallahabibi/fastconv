//! Apple Lossless (ALAC) decoder (gated behind the `alac` Cargo feature).

use crate::bits::BitReaderMsb;
use crate::error::{Error, Result};
use crate::model::{AudioBuffer, AudioParams};

const ID_SCE: u32 = 0;
const ID_CPE: u32 = 1;
const ID_CCE: u32 = 2;
const ID_LFE: u32 = 3;
const ID_DSE: u32 = 4;
const ID_PCE: u32 = 5;
const ID_FIL: u32 = 6;
const ID_END: u32 = 7;

const MAX_ALAC_CHANNELS: usize = 8;
const MAX_ALAC_FRAME_SAMPLES: usize = 65_536;

/// Parsed 24-byte `ALACSpecificConfig` magic cookie.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AlacConfig {
    pub frame_length: u32,
    pub compatible_version: u8,
    pub bit_depth: u8,
    pub pb: u8,
    pub mb: u8,
    pub kb: u8,
    pub channels: u8,
    pub max_run: u16,
    pub max_frame_bytes: u32,
    pub avg_bit_rate: u32,
    pub sample_rate: u32,
}

/// Parses a 24-byte `ALACSpecificConfig` magic cookie (or 28+ bytes starting
/// with a 4-byte `FullBox` version/flags prefix).
///
/// # Errors
/// Returns [`Error::InvalidData`] if truncated or invalid.
///
/// Cookie format: `ALACSpecificConfig`.
pub fn parse_alac_cookie(raw: &[u8]) -> Result<AlacConfig> {
    let cookie = if raw.len() == 24 {
        raw
    } else if raw.len() >= 28 {
        &raw[4..28]
    } else {
        return Err(Error::invalid("ALAC magic cookie truncated"));
    };
    let cfg = AlacConfig {
        frame_length: u32::from_be_bytes([cookie[0], cookie[1], cookie[2], cookie[3]]),
        compatible_version: cookie[4],
        bit_depth: cookie[5],
        pb: cookie[6],
        mb: cookie[7],
        kb: cookie[8],
        channels: cookie[9],
        max_run: u16::from_be_bytes([cookie[10], cookie[11]]),
        max_frame_bytes: u32::from_be_bytes([cookie[12], cookie[13], cookie[14], cookie[15]]),
        avg_bit_rate: u32::from_be_bytes([cookie[16], cookie[17], cookie[18], cookie[19]]),
        sample_rate: u32::from_be_bytes([cookie[20], cookie[21], cookie[22], cookie[23]]),
    };
    if cfg.compatible_version != 0 {
        return Err(Error::unsupported("unsupported ALAC compatible_version"));
    }
    if !matches!(cfg.bit_depth, 8 | 16 | 20 | 24 | 32) {
        return Err(Error::invalid("unsupported ALAC bit depth"));
    }
    if cfg.channels == 0 || usize::from(cfg.channels) > MAX_ALAC_CHANNELS {
        return Err(Error::invalid("invalid ALAC channel count"));
    }
    if cfg.sample_rate == 0 {
        return Err(Error::invalid("ALAC sample rate is zero"));
    }
    if cfg.frame_length == 0 || cfg.frame_length as usize > MAX_ALAC_FRAME_SAMPLES {
        return Err(Error::invalid("ALAC frame length out of range"));
    }
    if cfg.kb == 0 {
        return Err(Error::invalid("ALAC Rice history limit (kb) is zero"));
    }
    Ok(cfg)
}

/// Pure-Rust Apple Lossless packet decoder.
#[derive(Debug, Clone)]
pub struct AlacDecoder {
    cfg: AlacConfig,
    ch_bufs: Vec<Vec<i32>>,
    extra_buf: Vec<i32>,
    residual_buf: Vec<i32>,
}

impl AlacDecoder {
    /// Creates a decoder from validated track parameters carrying a magic cookie
    /// in `extra_data`.
    ///
    /// # Errors
    /// Returns [`Error`] for missing or invalid `ALACSpecificConfig`.
    pub fn new(params: &AudioParams) -> Result<Self> {
        let cfg = parse_alac_cookie(&params.extra_data)?;
        let ch = usize::from(cfg.channels);
        let mut ch_bufs = Vec::with_capacity(ch);
        for _ in 0..ch {
            let mut v = Vec::new();
            v.try_reserve_exact(cfg.frame_length as usize)
                .map_err(|_| Error::limit("failed to allocate ALAC channel buffer"))?;
            ch_bufs.push(v);
        }
        let mut residual_buf = Vec::new();
        residual_buf
            .try_reserve_exact(cfg.frame_length as usize)
            .map_err(|_| Error::limit("failed to allocate ALAC residual buffer"))?;
        Ok(Self {
            cfg,
            ch_bufs,
            extra_buf: Vec::new(),
            residual_buf,
        })
    }

    /// Decodes one ALAC packet into `out`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidData`] on malformed syntax or unsupported elements.
    #[allow(
        clippy::too_many_lines,
        reason = "element dispatch + channel reorder + native output scaling in one pass"
    )]
    pub fn decode_packet(&mut self, data: &[u8], out: &mut AudioBuffer) -> Result<()> {
        if data.is_empty() {
            out.clear(self.cfg.sample_rate, u16::from(self.cfg.channels));
            return Ok(());
        }
        let mut br = BitReaderMsb::new(data);
        let total_channels = usize::from(self.cfg.channels);
        let mut decoded_ch = 0_usize;
        let mut out_frames = 0_usize;

        loop {
            let tag = br.read_u32(3)?;
            match tag {
                ID_END => break,
                ID_SCE | ID_LFE => {
                    let _elem_tag = br.read_u32(4)?;
                    if decoded_ch >= total_channels {
                        return Err(Error::invalid("ALAC packet has too many channels"));
                    }
                    let n = self.decode_element(&mut br, decoded_ch, 1)?;
                    if decoded_ch == 0 {
                        out_frames = n;
                    } else if n != out_frames {
                        return Err(Error::invalid("ALAC element frame length mismatch"));
                    }
                    decoded_ch += 1;
                }
                ID_CPE => {
                    let _elem_tag = br.read_u32(4)?;
                    if decoded_ch + 2 > total_channels {
                        return Err(Error::invalid("ALAC CPE exceeds track channel count"));
                    }
                    let n = self.decode_element(&mut br, decoded_ch, 2)?;
                    if decoded_ch == 0 {
                        out_frames = n;
                    } else if n != out_frames {
                        return Err(Error::invalid("ALAC element frame length mismatch"));
                    }
                    decoded_ch += 2;
                }
                ID_DSE => {
                    let _elem_tag = br.read_u32(4)?;
                    let byte_align = br.read_bit()?;
                    let mut count = br.read_u32(8)? as usize;
                    if count == 255 {
                        count += br.read_u32(8)? as usize;
                    }
                    if byte_align {
                        br.align_to_byte();
                    }
                    for _ in 0..count {
                        let _ = br.read_u32(8)?;
                    }
                }
                ID_FIL => {
                    let mut count = br.read_u32(4)? as usize;
                    if count == 15 {
                        count = count + br.read_u32(8)? as usize - 1;
                    }
                    for _ in 0..count {
                        let _ = br.read_u32(8)?;
                    }
                }
                ID_CCE | ID_PCE => {
                    return Err(Error::unsupported("ALAC CCE/PCE elements not supported"));
                }
                _ => return Err(Error::invalid("invalid ALAC element tag")),
            }
        }

        if decoded_ch != total_channels {
            return Err(Error::invalid(
                "ALAC packet decoded fewer channels than expected",
            ));
        }

        // Remap ALAC element order to standard WAVE/FFmpeg speaker order.
        let ch_order: &[usize] = match total_channels {
            1 => &[0],
            3 => &[1, 2, 0],                // C,L,R -> L,R,C
            4 => &[1, 2, 0, 3],             // C,L,R,Cs -> L,R,C,Cs
            5 => &[1, 2, 0, 3, 4],          // C,L,R,Ls,Rs -> L,R,C,Ls,Rs
            6 => &[1, 2, 0, 5, 3, 4],       // C,L,R,Ls,Rs,LFE -> L,R,C,LFE,Ls,Rs
            7 => &[1, 2, 0, 6, 5, 3, 4],    // C,L,R,Ls,Rs,Cs,LFE -> L,R,C,LFE,Cs,Ls,Rs (AAC 6.1)
            8 => &[3, 4, 0, 7, 1, 2, 5, 6], // C,Lc,Rc,L,R,Ls,Rs,LFE -> L,R,C,LFE,Lc,Rc,Ls,Rs (MPEG 7.1 B)
            _ => &[0, 1],
        };

        let total_samples = out_frames
            .checked_mul(total_channels)
            .ok_or_else(|| Error::invalid("ALAC output size overflow"))?;
        let ch_u16 = u16::from(self.cfg.channels);
        if self.cfg.bit_depth <= 16 {
            let shift = 16_u32.saturating_sub(u32::from(self.cfg.bit_depth));
            let dst = out.reset_i16(self.cfg.sample_rate, ch_u16, total_samples)?;
            for i in 0..out_frames {
                for (out_ch, &src_ch) in ch_order.iter().enumerate() {
                    let s = self.ch_bufs[src_ch][i] << shift;
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        dst[i * total_channels + out_ch] = s as i16;
                    }
                }
            }
        } else {
            let shift = 32_u32.saturating_sub(u32::from(self.cfg.bit_depth));
            let dst = out.reset_i32(self.cfg.sample_rate, ch_u16, total_samples)?;
            for i in 0..out_frames {
                for (out_ch, &src_ch) in ch_order.iter().enumerate() {
                    dst[i * total_channels + out_ch] = self.ch_bufs[src_ch][i] << shift;
                }
            }
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_lines,
        reason = "single element decode keeping header, entropy, FIR, unmix, and LSB assembly together"
    )]
    fn decode_element(
        &mut self,
        br: &mut BitReaderMsb<'_>,
        ch_base: usize,
        ch_count: usize,
    ) -> Result<usize> {
        let _unused = br.read_u32(12)?;
        let partial = br.read_bit()?;
        let bytes_shifted = br.read_u32(2)?;
        if bytes_shifted == 3 {
            return Err(Error::invalid("invalid ALAC bytes_shifted value 3"));
        }
        let escape = br.read_bit()?;
        let num_samples = if partial {
            br.read_u32(32)? as usize
        } else {
            self.cfg.frame_length as usize
        };
        if num_samples == 0 || num_samples > MAX_ALAC_FRAME_SAMPLES {
            return Err(Error::invalid("ALAC element sample count out of range"));
        }
        let extra_bits = bytes_shifted * 8;
        let bit_depth = u32::from(self.cfg.bit_depth);

        for c in 0..ch_count {
            self.ch_bufs[ch_base + c].clear();
            self.ch_bufs[ch_base + c]
                .try_reserve(num_samples)
                .map_err(|_| Error::limit("failed to grow ALAC channel buffer"))?;
        }

        if escape {
            // Uncompressed verbatim samples (interleaved for CPE).
            for _ in 0..num_samples {
                for c in 0..ch_count {
                    let s = br.read_i32(bit_depth)?;
                    self.ch_bufs[ch_base + c].push(s);
                }
            }
            return Ok(num_samples);
        }

        let chan_bits = (bit_depth + u32::from(ch_count == 2)).saturating_sub(extra_bits);
        if chan_bits == 0 || chan_bits > 32 {
            return Err(Error::invalid("invalid ALAC internal channel bit width"));
        }
        let mix_bits = br.read_u32(8)?;
        let mix_res = br.read_i32(8)?;

        let mut mode = [0_u32; 2];
        let mut den_shift = [0_u32; 2];
        let mut pb_factor = [0_u32; 2];
        let mut coeffs = [[0_i32; 32]; 2];
        let mut num_coeffs = [0_usize; 2];
        for c in 0..ch_count {
            mode[c] = br.read_u32(4)?;
            den_shift[c] = br.read_u32(4)?;
            pb_factor[c] = br.read_u32(3)?;
            let nc = br.read_u32(5)? as usize;
            num_coeffs[c] = nc;
            for coeff in &mut coeffs[c][..nc] {
                *coeff = br.read_i32(16)?;
            }
        }

        // Trailing LSB bytes for >16-bit lossless streams.
        self.extra_buf.clear();
        if extra_bits > 0 {
            let need = num_samples
                .checked_mul(ch_count)
                .ok_or_else(|| Error::invalid("ALAC extra-bits count overflow"))?;
            self.extra_buf
                .try_reserve(need)
                .map_err(|_| Error::limit("failed to allocate ALAC extra-bits buffer"))?;
            for _ in 0..need {
                self.extra_buf.push(br.read_u32(extra_bits)?.cast_signed());
            }
        }

        // Entropy decode + adaptive FIR unprediction per channel.
        for c in 0..ch_count {
            self.residual_buf.clear();
            self.residual_buf
                .try_reserve(num_samples)
                .map_err(|_| Error::limit("failed to grow ALAC residual buffer"))?;
            let pb = (pb_factor[c] * u32::from(self.cfg.pb)) >> 2;
            ag_decode(
                br,
                num_samples,
                chan_bits,
                u32::from(self.cfg.mb),
                pb,
                u32::from(self.cfg.kb),
                u32::from(self.cfg.max_run),
                &mut self.residual_buf,
            )?;
            let dst = &mut self.ch_bufs[ch_base + c];
            dst.resize(num_samples, 0);
            if mode[c] == 0 {
                unpredict(
                    &self.residual_buf,
                    dst,
                    &mut coeffs[c][..num_coeffs[c]],
                    den_shift[c],
                    chan_bits,
                );
            } else {
                // Mode 15: special order-31 differential followed by adaptive FIR.
                let mut temp = Vec::new();
                temp.try_reserve_exact(num_samples)
                    .map_err(|_| Error::limit("failed to allocate ALAC mode-15 buffer"))?;
                temp.resize(num_samples, 0);
                let mut diff_dummy = [0_i32; 31];
                unpredict(
                    &self.residual_buf,
                    &mut temp,
                    &mut diff_dummy,
                    den_shift[c],
                    chan_bits,
                );
                unpredict(
                    &temp,
                    dst,
                    &mut coeffs[c][..num_coeffs[c]],
                    den_shift[c],
                    chan_bits,
                );
            }
        }

        // Stereo inverse mixing (unmix).
        if ch_count == 2 && mix_res != 0 {
            if mix_bits >= 32 {
                return Err(Error::invalid("ALAC stereo mix shift out of range"));
            }
            let (left_slice, right_slice) = self.ch_bufs[ch_base..ch_base + 2].split_at_mut(1);
            let ch0 = &mut left_slice[0];
            let ch1 = &mut right_slice[0];
            for (a, b) in ch0.iter_mut().zip(ch1.iter_mut()) {
                let right = i64::from(*a) - ((i64::from(*b) * i64::from(mix_res)) >> mix_bits);
                let left = right + i64::from(*b);
                *a = i32::try_from(left).unwrap_or(if left < 0 { i32::MIN } else { i32::MAX });
                *b = i32::try_from(right).unwrap_or(if right < 0 { i32::MIN } else { i32::MAX });
            }
        }

        // Restore LSB extra bits if present.
        if extra_bits > 0 {
            for i in 0..num_samples {
                for c in 0..ch_count {
                    let extra = self.extra_buf[i * ch_count + c];
                    self.ch_bufs[ch_base + c][i] =
                        (self.ch_bufs[ch_base + c][i] << extra_bits) | extra;
                }
            }
        }

        Ok(num_samples)
    }
}

/// Adaptive Golomb-Rice entropy decoder (exact inverse of `ag_lib` / `fc-alac`).
#[allow(clippy::too_many_arguments)]
fn ag_decode(
    br: &mut BitReaderMsb<'_>,
    num_samples: usize,
    chan_bits: u32,
    mb0: u32,
    pb: u32,
    kb: u32,
    _max_run: u32,
    out: &mut Vec<i32>,
) -> Result<()> {
    let mut mb = mb0;
    let mut zmode = 0_u32;
    let mut i = 0_usize;
    let bit_mask = if chan_bits >= 32 {
        u32::MAX
    } else {
        (1_u32 << chan_bits) - 1
    };

    while i < num_samples {
        let k = ((mb >> 9) + 3).ilog2().min(kb);
        let n = read_ag_code(br, k, chan_bits)?;
        let val = n.wrapping_add(zmode);
        let signed = sign_extend_alac(
            ((val >> 1) ^ (0_u32.wrapping_sub(val & 1))) & bit_mask,
            chan_bits,
        );
        out.push(signed);
        i += 1;
        zmode = 0;

        if val > 0xFFFF {
            mb = 0xFFFF;
        } else {
            mb = mb
                .wrapping_add(pb.wrapping_mul(val))
                .wrapping_sub(pb.wrapping_mul(mb) >> 9);
        }

        if mb < 128 && i < num_samples {
            let run_k = (mb.leading_zeros().saturating_sub(24) + ((mb + 16) >> 6)).min(kb);
            let run = read_ag_code(br, run_k, 16)?;
            let emit = (run as usize).min(num_samples - i);
            out.resize(out.len() + emit, 0);
            i += emit;
            if run <= 0xFFFF {
                zmode = 1;
            }
            mb = 0;
        }
    }
    Ok(())
}

fn read_ag_code(br: &mut BitReaderMsb<'_>, k: u32, bits: u32) -> Result<u32> {
    let (ones, saw_zero) = br.read_unary_ones(9);
    if ones >= 9 {
        return br.read_u32(bits);
    }
    if !saw_zero {
        return Err(Error::invalid("unexpected EOF in ALAC Rice prefix"));
    }
    if k <= 1 {
        return Ok(ones);
    }
    let m = (1_u32 << k) - 1;
    let rem = br.peek_u32(k);
    if rem > 1 {
        let _ = br.read_u32(k)?;
        Ok(ones * m + rem - 1)
    } else {
        let _ = br.read_u32(k - 1)?;
        Ok(ones * m)
    }
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "ALAC reference predictor coefficients wrap at signed 16-bit width"
)]
fn wrap_coeff_i16(v: i32) -> i32 {
    i32::from(v as i16)
}

#[inline]
fn sign_extend_alac(raw: u32, bits: u32) -> i32 {
    if bits >= 32 {
        raw.cast_signed()
    } else {
        let shift = 32 - bits;
        (raw << shift).cast_signed() >> shift
    }
}

/// Adaptive FIR unpredictor (exact inverse of Apple Lossless encoder predictor).
fn unpredict(
    residuals: &[i32],
    out: &mut [i32],
    coeffs: &mut [i32],
    den_shift: u32,
    chan_bits: u32,
) {
    let n = residuals.len().min(out.len());
    if n == 0 {
        return;
    }
    let num = coeffs.len();
    out[0] = residuals[0];
    if num == 0 {
        out[1..n].copy_from_slice(&residuals[1..n]);
        return;
    }
    if num == 31 {
        for i in 1..n {
            out[i] = sign_extend_alac(
                out[i - 1].wrapping_add(residuals[i]).cast_unsigned(),
                chan_bits,
            );
        }
        return;
    }
    let warm = num.min(n - 1);
    for i in 1..=warm {
        out[i] = sign_extend_alac(
            out[i - 1].wrapping_add(residuals[i]).cast_unsigned(),
            chan_bits,
        );
    }
    let den_half = if den_shift > 0 {
        (1_i32 << den_shift) >> 1
    } else {
        0
    };
    for i in (num + 1)..n {
        let top = out[i - num - 1];
        let mut sum = 0_i32;
        for (j, &c) in coeffs.iter().enumerate() {
            let d = out[i - 1 - j].wrapping_sub(top);
            sum = sum.wrapping_add(c.wrapping_mul(d));
        }
        let pred = sum.wrapping_add(den_half) >> den_shift;
        let err = residuals[i];
        out[i] = sign_extend_alac(
            err.wrapping_add(top).wrapping_add(pred).cast_unsigned(),
            chan_bits,
        );

        // Adapt coefficients from the oldest tap (`j = num - 1`, weight 1) to
        // the newest tap (`j = 0`, weight `num`), matching `fc-alac`.
        if err > 0 {
            let mut e = err;
            for j in (0..num).rev() {
                let d = top.wrapping_sub(out[i - 1 - j]);
                let sign = d.signum();
                coeffs[j] = wrap_coeff_i16(coeffs[j].wrapping_sub(sign));
                let weight = i32::try_from(num - j).unwrap_or(0);
                e = e.wrapping_sub(weight.wrapping_mul((sign.wrapping_mul(d)) >> den_shift));
                if e <= 0 {
                    break;
                }
            }
        } else if err < 0 {
            let mut e = err;
            for j in (0..num).rev() {
                let d = top.wrapping_sub(out[i - 1 - j]);
                let sign = d.signum();
                coeffs[j] = wrap_coeff_i16(coeffs[j].wrapping_add(sign));
                let weight = i32::try_from(num - j).unwrap_or(0);
                e = e.wrapping_sub(weight.wrapping_mul(((-sign).wrapping_mul(d)) >> den_shift));
                if e >= 0 {
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::parse_alac_cookie;

    #[test]
    fn zero_rice_limit_cookie_is_rejected() {
        // 24-byte cookie with kb (byte 8) == 0 underflows the Rice decoder.
        let mut cookie = [0_u8; 24];
        cookie[0..4].copy_from_slice(&4096_u32.to_be_bytes());
        cookie[5] = 16;
        cookie[9] = 2;
        cookie[20..24].copy_from_slice(&44_100_u32.to_be_bytes());
        assert!(parse_alac_cookie(&cookie).is_err());
        cookie[8] = 14;
        assert!(parse_alac_cookie(&cookie).is_ok());
    }
}
