//! Vorbis I decoder (Xiph.Org Vorbis I specification), reusing `fc-vorbis`
//! MDCT transforms, window curves, and square-polar inverse coupling.

use fc_vorbis::coupling::square_polar_inverse;
use fc_vorbis::mdct::{Mdct, Windows};

use crate::bits::{BitReaderLsb, ilog};
use crate::error::{Error, Result};
use crate::model::{AudioBuffer, PcmSamples};
use crate::ogg::unpack_xiph_laced;

const MAX_CHANNELS: usize = 255;
const MAX_CODEBOOKS: usize = 256;
const MAX_CODEBOOK_ENTRIES: usize = 1_048_576;
const MAX_TOTAL_CODEBOOK_ENTRIES: usize = 4_194_304;
const MAX_BLOCKSIZE: usize = 8192;

/// Exact Vorbis I `FLOOR1_fromdB_LOOKUP` (256 entries, spec §9.2.2).
#[rustfmt::skip]
#[allow(
    clippy::excessive_precision,
    reason = "exact Xiph Vorbis I FLOOR1_fromdB_LOOKUP table values"
)]
const FLOOR1_INVERSE_DB_TABLE: [f32; 256] = [
    1.064_986_3e-07, 1.134_195_1e-07, 1.207_901_5e-07, 1.286_397_8e-07,
    1.369_995_1e-07, 1.459_025_1e-07, 1.553_840_8e-07, 1.654_818_1e-07,
    1.762_357_5e-07, 1.876_885_5e-07, 1.998_856_1e-07, 2.128_753_0e-07,
    2.267_091_3e-07, 2.414_419_7e-07, 2.571_322_3e-07, 2.738_421_3e-07,
    2.916_379_3e-07, 3.105_902_1e-07, 3.307_741_1e-07, 3.522_696_8e-07,
    3.751_621_4e-07, 3.995_422_9e-07, 4.255_068_0e-07, 4.531_586_3e-07,
    4.826_074_3e-07, 5.139_699_8e-07, 5.473_706_5e-07, 5.829_418_7e-07,
    6.208_247_2e-07, 6.611_694_1e-07, 7.041_359_2e-07, 7.498_946_4e-07,
    7.986_270_1e-07, 8.505_263_0e-07, 9.057_982_8e-07, 9.646_621_6e-07,
    1.027_351_3e-06, 1.094_114_4e-06, 1.165_216_1e-06, 1.240_938_4e-06,
    1.321_581_6e-06, 1.407_465_4e-06, 1.498_930_5e-06, 1.596_339_4e-06,
    1.700_078_5e-06, 1.810_559_2e-06, 1.928_219_5e-06, 2.053_526_1e-06,
    2.186_975_8e-06, 2.329_097_8e-06, 2.480_455_7e-06, 2.641_649_7e-06,
    2.813_319_0e-06, 2.996_144_3e-06, 3.190_850_6e-06, 3.398_210_1e-06,
    3.619_044_9e-06, 3.854_230_8e-06, 4.104_700_4e-06, 4.371_447_0e-06,
    4.655_528_2e-06, 4.958_070_7e-06, 5.280_274_0e-06, 5.623_416_0e-06,
    5.988_857_2e-06, 6.378_046_9e-06, 6.792_528_3e-06, 7.233_945_1e-06,
    7.704_047_6e-06, 8.204_700_0e-06, 8.737_887_6e-06, 9.305_724_8e-06,
    9.910_463_2e-06, 1.055_450_1e-05, 1.124_039_2e-05, 1.197_085_6e-05,
    1.274_878_9e-05, 1.357_727_8e-05, 1.445_960_6e-05, 1.539_927_2e-05,
    1.640_000_4e-05, 1.746_576_8e-05, 1.860_079_2e-05, 1.980_957_6e-05,
    2.109_691_4e-05, 2.246_791_1e-05, 2.392_800_2e-05, 2.548_297_8e-05,
    2.713_900_6e-05, 2.890_265_1e-05, 3.078_090_8e-05, 3.278_122_5e-05,
    3.491_153_4e-05, 3.718_028_2e-05, 3.959_646_6e-05, 4.216_966_7e-05,
    4.491_009_0e-05, 4.782_860_1e-05, 5.093_677_3e-05, 5.424_693_1e-05,
    5.777_220_2e-05, 6.152_656_5e-05, 6.552_490_8e-05, 6.978_308_5e-05,
    7.431_798_3e-05, 7.914_758_5e-05, 8.429_104_0e-05, 8.976_874_7e-05,
    9.560_242_6e-05, 0.000_101_815_21, 0.000_108_431_74, 0.000_115_478_24,
    0.000_122_982_67, 0.000_130_974_77, 0.000_139_486_25, 0.000_148_550_85,
    0.000_158_204_53, 0.000_168_485_55, 0.000_179_434_69, 0.000_191_095_36,
    0.000_203_513_82, 0.000_216_739_29, 0.000_230_824_23, 0.000_245_824_49,
    0.000_261_799_55, 0.000_278_812_76, 0.000_296_931_58, 0.000_316_227_87,
    0.000_336_778_14, 0.000_358_663_88, 0.000_381_971_88, 0.000_406_794_56,
    0.000_433_230_36, 0.000_461_384_11, 0.000_491_367_45, 0.000_523_299_27,
    0.000_557_306_21, 0.000_593_523_11, 0.000_632_093_58, 0.000_673_170_58,
    0.000_716_917_00, 0.000_763_506_30, 0.000_813_123_24, 0.000_865_964_57,
    0.000_922_239_83, 0.000_982_172_16, 0.001_045_999_2,  0.001_113_974_2,
    0.001_186_366_5,  0.001_263_463_3,  0.001_345_570_2,  0.001_433_012_9,
    0.001_526_138_2,  0.001_625_315_3,  0.001_730_937_4,  0.001_843_423_5,
    0.001_963_219_5,  0.002_090_800_6,  0.002_226_672_6,  0.002_371_374_3,
    0.002_525_479_5,  0.002_689_599_4,  0.002_864_384_7,  0.003_050_528_6,
    0.003_248_769_1,  0.003_459_892_5,  0.003_684_735_8,  0.003_924_190_6,
    0.004_179_206_6,  0.004_450_795_0,  0.004_740_032_8,  0.005_048_066_8,
    0.005_376_118_6,  0.005_725_489_1,  0.006_097_563_6,  0.006_493_817_6,
    0.006_915_822_5,  0.007_365_251_6,  0.007_843_887_1,  0.008_353_627_1,
    0.008_896_492_8,  0.009_474_637_0,  0.010_090_352,    0.010_746_080,
    0.011_444_421,    0.012_188_144,    0.012_980_198,    0.013_823_725,
    0.014_722_068,    0.015_678_791,    0.016_697_687,    0.017_782_797,
    0.018_938_423,    0.020_169_149,    0.021_479_854,    0.022_875_735,
    0.024_362_330,    0.025_945_531,    0.027_631_618,    0.029_427_276,
    0.031_339_626,    0.033_376_252,    0.035_545_228,    0.037_855_157,
    0.040_315_199,    0.042_935_108,    0.045_725_273,    0.048_696_758,
    0.051_861_348,    0.055_231_591,    0.058_820_850,    0.062_643_361,
    0.066_714_279,    0.071_049_749,    0.075_666_962,    0.080_584_227,
    0.085_821_044,    0.091_398_179,    0.097_337_747,    0.103_663_30,
    0.110_399_93,     0.117_574_34,     0.125_214_98,     0.133_352_15,
    0.142_018_13,     0.151_247_27,     0.161_076_17,     0.171_543_80,
    0.182_691_68,     0.194_564_02,     0.207_207_88,     0.220_673_42,
    0.235_014_02,     0.250_286_56,     0.266_551_59,     0.283_873_61,
    0.302_321_32,     0.321_967_86,     0.342_891_14,     0.365_174_14,
    0.388_905_21,     0.414_178_47,     0.441_094_12,     0.469_758_90,
    0.500_286_48,     0.532_797_91,     0.567_422_12,     0.604_296_40,
    0.643_566_99,     0.685_389_59,     0.729_930_07,     0.777_365_04,
    0.827_882_60,     0.881_683_07,     0.938_979_8,      1.0,
];

/// Binary Huffman tree node for LSB-first Vorbis codebooks.
#[derive(Debug, Clone, Copy)]
struct HuffNode {
    /// Non-negative values are leaf entry indices; `-1` means internal node.
    entry: i32,
    left: u32,
    right: u32,
    full: bool,
}

#[derive(Debug, Clone)]
struct VqInfo {
    lookup_type: u8,
    min_val: f32,
    delta_val: f32,
    sequence_p: bool,
    lookup_values: usize,
    multiplicands: Vec<u32>,
}

#[derive(Debug, Clone)]
struct Codebook {
    dimensions: usize,
    nodes: Vec<HuffNode>,
    single_entry: Option<(u32, u8)>,
    vq: Option<VqInfo>,
}

impl Codebook {
    fn decode_scalar(&self, br: &mut BitReaderLsb<'_>) -> Result<u32> {
        if let Some((entry, len)) = self.single_entry {
            if len > 0 {
                br.skip_bits(u32::from(len))?;
            }
            return Ok(entry);
        }
        let mut node_idx = 0_usize;
        loop {
            let node = self
                .nodes
                .get(node_idx)
                .ok_or_else(|| Error::invalid("Vorbis Huffman walk out of bounds"))?;
            if node.entry >= 0 {
                return Ok(node.entry.cast_unsigned());
            }
            let bit = br.read_bit()?;
            let next = if bit { node.right } else { node.left };
            if next == u32::MAX {
                return Err(Error::invalid(format!(
                    "Vorbis invalid Huffman codeword (node={node_idx} bit={bit} nodes={})",
                    self.nodes.len()
                )));
            }
            node_idx = next as usize;
        }
    }

    fn decode_vq_into(&self, br: &mut BitReaderLsb<'_>, out: &mut [f32]) -> Result<()> {
        let entry = self.decode_scalar(br)? as usize;
        let vq = self
            .vq
            .as_ref()
            .ok_or_else(|| Error::invalid("Vorbis VQ decode on scalar codebook"))?;
        let dim = self.dimensions.min(out.len());
        let mut last = 0.0_f32;
        if vq.lookup_type == 1 {
            let mut idx_div = 1_usize;
            for slot in &mut out[..dim] {
                let offset = (entry / idx_div) % vq.lookup_values;
                let mult = vq
                    .multiplicands
                    .get(offset)
                    .copied()
                    .ok_or_else(|| Error::invalid("Vorbis VQ multiplicand index OOB"))?;
                #[allow(clippy::cast_precision_loss)]
                let val = mult as f32 * vq.delta_val + vq.min_val + last;
                *slot = val;
                if vq.sequence_p {
                    last = val;
                }
                idx_div = idx_div.saturating_mul(vq.lookup_values);
            }
        } else {
            let base = entry
                .checked_mul(self.dimensions)
                .ok_or_else(|| Error::invalid("Vorbis VQ offset overflow"))?;
            for (d, slot) in out[..dim].iter_mut().enumerate() {
                let m = *vq
                    .multiplicands
                    .get(base + d)
                    .ok_or_else(|| Error::invalid("Vorbis VQ multiplicand OOB"))?;
                #[allow(clippy::cast_precision_loss)]
                let val = m as f32 * vq.delta_val + vq.min_val + last;
                *slot = val;
                if vq.sequence_p {
                    last = val;
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
enum Floor {
    Floor0 {
        order: usize,
        rate: u32,
        bark_map_size: usize,
        amp_bits: u32,
        amp_offset: f32,
        books: Vec<usize>,
    },
    Floor1 {
        partitions: usize,
        partition_class_list: Vec<usize>,
        class_dimensions: Vec<usize>,
        class_subclasses: Vec<usize>,
        class_masterbooks: Vec<usize>,
        subclass_books: Vec<Vec<i32>>,
        multiplier: i32,
        x_list: Vec<i32>,
        x_sorted_order: Vec<usize>,
        low_neighbor: Vec<usize>,
        high_neighbor: Vec<usize>,
    },
}

#[derive(Debug, Clone)]
struct Residue {
    kind: u8,
    begin: usize,
    end: usize,
    partition_size: usize,
    classifications: usize,
    classbook: usize,
    books: Vec<[i32; 8]>,
}

#[derive(Debug, Clone)]
struct Mapping {
    submaps: usize,
    coupling_mag: Vec<usize>,
    coupling_ang: Vec<usize>,
    mux: Vec<usize>,
    submap_floor: Vec<usize>,
    submap_residue: Vec<usize>,
}

#[derive(Debug, Clone, Copy)]
struct Mode {
    blockflag: bool,
    mapping: usize,
}

#[derive(Debug, Clone)]
enum FloorData {
    None,
    F0 { amp: f32, lsp: Vec<f32> },
    F1 { y: Vec<i32>, step2_flag: Vec<bool> },
}

/// Vorbis I decoder supporting Floor0/Floor1, Residue0/1/2, channel coupling,
/// and short/long MDCT window switching via `fc-vorbis`.
pub struct VorbisDecoder {
    channels: usize,
    sample_rate: u32,
    bs_short: usize,
    bs_long: usize,
    codebooks: Vec<Codebook>,
    floors: Vec<Floor>,
    residues: Vec<Residue>,
    mappings: Vec<Mapping>,
    modes: Vec<Mode>,
    mdct_short: Mdct,
    mdct_long: Mdct,
    short_curve: Vec<f32>,
    long_curve: Vec<f32>,
    prev_long: Option<bool>,
    prev_right: Vec<Vec<f32>>,
    /// Reusable per-channel work vectors.
    spectrum: Vec<Vec<f32>>,
    window_buf: Vec<f32>,
    imdct_buf: Vec<f32>,
}

impl VorbisDecoder {
    /// Initializes a decoder from a Xiph-laced bundle of the 3 Vorbis headers
    /// (`ident`, `comment`, `setup`).
    ///
    /// # Errors
    /// Returns [`Error`] for malformed header packets or unsupported limits.
    pub fn from_xiph_headers(data: &[u8]) -> Result<Self> {
        let (ident, comment, setup) = unpack_xiph_laced(data)?;
        Self::new(ident, comment, setup)
    }

    /// Initializes a decoder from the three Vorbis header packets.
    ///
    /// # Errors
    /// Returns [`Error`] for malformed headers or unsupported parameters.
    pub fn new(ident: &[u8], _comment: &[u8], setup: &[u8]) -> Result<Self> {
        if ident.len() < 30 || &ident[..7] != b"\x01vorbis" {
            return Err(Error::invalid("invalid Vorbis identification header"));
        }
        let version = u32::from_le_bytes([ident[7], ident[8], ident[9], ident[10]]);
        if version != 0 {
            return Err(Error::unsupported("unsupported Vorbis version"));
        }
        let channels = usize::from(ident[11]);
        let sample_rate = u32::from_le_bytes([ident[12], ident[13], ident[14], ident[15]]);
        if channels == 0 || channels > MAX_CHANNELS || sample_rate == 0 {
            return Err(Error::invalid("invalid Vorbis channels or sample rate"));
        }
        let bs0_exp = u32::from(ident[28] & 0x0F);
        let bs1_exp = u32::from(ident[28] >> 4);
        if !(6..=13).contains(&bs0_exp) || !(6..=13).contains(&bs1_exp) || bs0_exp > bs1_exp {
            return Err(Error::invalid("invalid Vorbis blocksize exponents"));
        }
        if (ident[29] & 1) == 0 {
            return Err(Error::invalid("Vorbis ident framing bit is zero"));
        }
        let bs_short = 1_usize << bs0_exp;
        let bs_long = 1_usize << bs1_exp;
        if bs_long > MAX_BLOCKSIZE {
            return Err(Error::invalid("Vorbis blocksize exceeds 8192"));
        }

        if setup.len() < 8 || &setup[..7] != b"\x05vorbis" {
            return Err(Error::invalid("invalid Vorbis setup header"));
        }
        let mut br = BitReaderLsb::new(&setup[7..]);
        let codebooks = parse_codebooks(&mut br)?;

        // Time-domain transforms (reserved, must all be 0).
        let time_count = br.read_u32(6)? as usize + 1;
        for _ in 0..time_count {
            if br.read_u32(16)? != 0 {
                return Err(Error::invalid("non-zero Vorbis time-domain transform"));
            }
        }

        let floors = parse_floors(&mut br, codebooks.len())?;
        let residues = parse_residues(&mut br, codebooks.len())?;
        let mappings = parse_mappings(&mut br, channels, floors.len(), residues.len())?;
        let modes = parse_modes(&mut br, mappings.len())?;
        if !br.read_bit()? {
            return Err(Error::invalid("Vorbis setup framing bit is zero"));
        }

        let mdct_short = Mdct::new(bs_short)?;
        let mdct_long = Mdct::new(bs_long)?;
        let short_curve = mdct_short.window_curve().to_vec();
        let long_curve = mdct_long.window_curve().to_vec();

        let mut prev_right = Vec::new();
        prev_right
            .try_reserve_exact(channels)
            .map_err(|_| Error::limit("failed to allocate Vorbis overlap buffer"))?;
        let mut spectrum = Vec::new();
        spectrum
            .try_reserve_exact(channels)
            .map_err(|_| Error::limit("failed to allocate Vorbis spectrum buffer"))?;
        for _ in 0..channels {
            let mut r = Vec::new();
            r.try_reserve_exact(bs_long / 2)
                .map_err(|_| Error::limit("failed to allocate Vorbis overlap slice"))?;
            prev_right.push(r);
            let mut s = Vec::new();
            s.try_reserve_exact(bs_long / 2)
                .map_err(|_| Error::limit("failed to allocate Vorbis spectrum slice"))?;
            spectrum.push(s);
        }

        Ok(Self {
            channels,
            sample_rate,
            bs_short,
            bs_long,
            codebooks,
            floors,
            residues,
            mappings,
            modes,
            mdct_short,
            mdct_long,
            short_curve,
            long_curve,
            prev_long: None,
            prev_right,
            spectrum,
            window_buf: vec![0.0; bs_long],
            imdct_buf: vec![0.0; bs_long],
        })
    }

    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    #[must_use]
    pub fn channels(&self) -> u16 {
        u16::try_from(self.channels).unwrap_or(0)
    }

    /// Decodes one Vorbis audio packet into `out`. The first packet primes the
    /// overlap-add buffer and produces an empty buffer.
    ///
    /// # Errors
    /// Returns [`Error`] on malformed audio packet syntax.
    #[allow(
        clippy::too_many_lines,
        reason = "Vorbis I §4.3 packet decode pipeline (floor, coupling, residue, IMDCT, overlap-add)"
    )]
    pub fn decode_packet(&mut self, packet: &[u8], out: &mut AudioBuffer) -> Result<()> {
        let ch_u16 = self.channels();
        if packet.is_empty() {
            out.clear(self.sample_rate, ch_u16);
            return Ok(());
        }
        let mut br = BitReaderLsb::new(packet);
        if br.read_bit()? {
            return Err(Error::invalid("Vorbis packet is not an audio packet"));
        }
        let mode_bits = ilog(i32::try_from(self.modes.len()).unwrap_or(1) - 1);
        let mode_idx = if mode_bits == 0 {
            0
        } else {
            br.read_u32(mode_bits)? as usize
        };
        let mode = *self
            .modes
            .get(mode_idx)
            .ok_or_else(|| Error::invalid("Vorbis mode index out of range"))?;
        let cur_long = mode.blockflag;
        let (prev_flag, next_flag) = if cur_long {
            let prev_flag = br.read_bit()?;
            let next_flag = br.read_bit()?;
            (prev_flag, next_flag)
        } else {
            (false, false)
        };
        let n = if cur_long {
            self.bs_long
        } else {
            self.bs_short
        };
        let half = n / 2;
        let mapping = &self.mappings[mode.mapping];

        // Decode floor curves.
        let mut floor_data = Vec::with_capacity(self.channels);
        let mut no_residue = vec![false; self.channels];
        for (ch, slot) in no_residue.iter_mut().enumerate().take(self.channels) {
            let submap = mapping.mux.get(ch).copied().unwrap_or(0);
            let floor_idx = mapping.submap_floor[submap];
            let fd = decode_floor(&self.floors[floor_idx], &self.codebooks, &mut br)?;
            if matches!(fd, FloorData::None) {
                *slot = true;
            }
            floor_data.push(fd);
        }

        // Propagate nonzero flag across coupling pairs (spec §4.3.2).
        for (&mag, &ang) in mapping.coupling_mag.iter().zip(mapping.coupling_ang.iter()) {
            if !no_residue[mag] || !no_residue[ang] {
                no_residue[mag] = false;
                no_residue[ang] = false;
            }
        }

        // Clear spectrum buffers.
        for ch in 0..self.channels {
            self.spectrum[ch].clear();
            self.spectrum[ch].resize(half, 0.0);
        }

        // Decode residues per submap.
        for submap in 0..mapping.submaps {
            let mut ch_list = Vec::new();
            let mut do_not_decode = Vec::new();
            for (ch, &skip) in no_residue.iter().enumerate().take(self.channels) {
                if mapping.mux.get(ch).copied().unwrap_or(0) == submap {
                    ch_list.push(ch);
                    do_not_decode.push(skip);
                }
            }
            if ch_list.is_empty() {
                continue;
            }
            let res_idx = mapping.submap_residue[submap];
            let res = &self.residues[res_idx];
            decode_residue(
                res,
                &self.codebooks,
                &mut br,
                half,
                &ch_list,
                &do_not_decode,
                &mut self.spectrum,
            )?;
        }

        // Inverse square-polar channel coupling in reverse order.
        for step in (0..mapping.coupling_mag.len()).rev() {
            let mag = mapping.coupling_mag[step];
            let ang = mapping.coupling_ang[step];
            if mag == ang {
                continue;
            }
            if mag < ang {
                let (head, tail) = self.spectrum.split_at_mut(ang);
                square_polar_inverse(&mut head[mag][..half], &mut tail[0][..half]);
            } else {
                let (head, tail) = self.spectrum.split_at_mut(mag);
                square_polar_inverse(&mut tail[0][..half], &mut head[ang][..half]);
            }
        }

        // Synthesize floor curve * residue.
        let mut floor_curve = vec![0.0_f32; half];
        for (ch, fd) in floor_data.iter().enumerate() {
            if no_residue[ch] {
                self.spectrum[ch].fill(0.0);
                continue;
            }
            let submap = mapping.mux.get(ch).copied().unwrap_or(0);
            let floor_idx = mapping.submap_floor[submap];
            render_floor(&self.floors[floor_idx], fd, &mut floor_curve);
            for (spec, &fl) in self.spectrum[ch][..half].iter_mut().zip(floor_curve.iter()) {
                *spec *= fl;
            }
        }

        // Inverse MDCT + synthesis window.
        let windows = Windows::new(
            &self.short_curve,
            &self.long_curve,
            self.bs_short,
            self.bs_long,
        )?;
        windows.fill(&mut self.window_buf[..n], prev_flag, cur_long, next_flag);

        let out_frames = if let Some(prev_was_long) = self.prev_long {
            let prev_bs = if prev_was_long {
                self.bs_long
            } else {
                self.bs_short
            };
            (prev_bs + n) / 4
        } else {
            0
        };

        let mut produced = Vec::new();
        if out_frames > 0 {
            let total = out_frames
                .checked_mul(self.channels)
                .ok_or_else(|| Error::invalid("Vorbis output size overflow"))?;
            produced
                .try_reserve_exact(total)
                .map_err(|_| Error::limit("failed to allocate Vorbis output PCM"))?;
            produced.resize(total, 0.0);
        }

        let prev_half = self.prev_long.map_or(0, |l| {
            if l {
                self.bs_long / 2
            } else {
                self.bs_short / 2
            }
        });
        let left_center = prev_half / 2;
        let cur_center = half / 2;
        // Overlap region length = min(prev_half, half).
        let overlap = prev_half.min(half);
        let prev_skip = prev_half.saturating_sub(overlap) / 2;
        let cur_skip = half.saturating_sub(overlap) / 2;

        let ch_order: &[usize] = match self.channels {
            3 => &[0, 2, 1],                // FL, FC, FR -> FL, FR, FC
            5 => &[0, 2, 1, 3, 4],          // FL, FC, FR, RL, RR -> FL, FR, FC, RL, RR
            6 => &[0, 2, 1, 5, 3, 4],       // FL, FC, FR, RL, RR, LFE -> FL, FR, FC, LFE, RL, RR
            7 => &[0, 2, 1, 6, 5, 3, 4], // FL, FC, FR, SL, SR, BC, LFE -> FL, FR, FC, LFE, BC, SL, SR
            8 => &[0, 2, 1, 7, 5, 6, 3, 4], // FL, FC, FR, SL, SR, RL, RR, LFE -> FL, FR, FC, LFE, RL, RR, SL, SR
            _ => &[],
        };
        for ch in 0..self.channels {
            if cur_long {
                self.mdct_long
                    .imdct(&self.spectrum[ch][..half], &mut self.imdct_buf[..n]);
            } else {
                self.mdct_short
                    .imdct(&self.spectrum[ch][..half], &mut self.imdct_buf[..n]);
            }
            for (sample, &win) in self.imdct_buf[..n]
                .iter_mut()
                .zip(self.window_buf[..n].iter())
            {
                *sample *= win;
            }
            if out_frames > 0 {
                let out_ch = ch_order.iter().position(|&src| src == ch).unwrap_or(ch);
                let mut cursor = 0_usize;
                // Leading flat part of previous right half (when prev long, cur short).
                for i in 0..prev_skip {
                    if cursor < out_frames {
                        produced[cursor * self.channels + out_ch] = self.prev_right[ch][i];
                        cursor += 1;
                    }
                }
                // Cross-fade overlap region.
                for i in 0..overlap {
                    if cursor < out_frames {
                        produced[cursor * self.channels + out_ch] =
                            self.prev_right[ch][prev_skip + i] + self.imdct_buf[cur_skip + i];
                        cursor += 1;
                    }
                }
                // Trailing flat part of current left half (when prev short, cur long).
                for i in 0..cur_skip {
                    if cursor < out_frames {
                        produced[cursor * self.channels + out_ch] =
                            self.imdct_buf[cur_skip + overlap + i];
                        cursor += 1;
                    }
                }
                let _ = (left_center, cur_center);
            }
            self.prev_right[ch].clear();
            self.prev_right[ch].extend_from_slice(&self.imdct_buf[half..n]);
        }
        self.prev_long = Some(cur_long);

        if out_frames == 0 {
            out.clear(self.sample_rate, ch_u16);
        } else {
            out.sample_rate = self.sample_rate;
            out.channels = ch_u16;
            out.samples = PcmSamples::F32(produced);
        }
        Ok(())
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "Vorbis I codebook header parsing (lengths, tree build, VQ multiplicands)"
)]
fn parse_codebooks(br: &mut BitReaderLsb<'_>) -> Result<Vec<Codebook>> {
    let count = br.read_u32(8)? as usize + 1;
    if count > MAX_CODEBOOKS {
        return Err(Error::invalid("Vorbis codebook count exceeds 256"));
    }
    let mut books = Vec::new();
    books
        .try_reserve_exact(count)
        .map_err(|_| Error::limit("failed to allocate Vorbis codebooks"))?;
    let mut total_entries = 0_usize;
    let mut total_multiplicands = 0_usize;

    for _ in 0..count {
        let sync = br.read_u32(24)?;
        if sync != 0x564_342 {
            return Err(Error::invalid("bad Vorbis codebook sync pattern"));
        }
        let dimensions = br.read_u32(16)? as usize;
        let entries = br.read_u32(24)? as usize;
        if entries > MAX_CODEBOOK_ENTRIES {
            return Err(Error::limit("Vorbis codebook entry count exceeds cap"));
        }
        total_entries = total_entries
            .checked_add(entries)
            .ok_or_else(|| Error::limit("Vorbis total codebook entries overflow"))?;
        if total_entries > MAX_TOTAL_CODEBOOK_ENTRIES {
            return Err(Error::limit("Vorbis total codebook entries exceed cap"));
        }

        let ordered = br.read_bit()?;
        let mut lengths = Vec::new();
        lengths
            .try_reserve_exact(entries)
            .map_err(|_| Error::limit("failed to allocate Vorbis codeword lengths"))?;
        if ordered {
            let mut cur_len = br.read_u32(5)? + 1;
            let mut cur_entry = 0_usize;
            while cur_entry < entries {
                if cur_len > 32 {
                    return Err(Error::invalid("Vorbis ordered codeword length > 32"));
                }
                let rem = i32::try_from(entries - cur_entry).unwrap_or(0);
                let bits = ilog(rem);
                let run = if bits == 0 {
                    0
                } else {
                    br.read_u32(bits)? as usize
                };
                if cur_entry + run > entries {
                    return Err(Error::invalid("Vorbis ordered codeword run overflows"));
                }
                let len_u8 = u8::try_from(cur_len).unwrap_or(0);
                lengths.resize(cur_entry + run, len_u8);
                cur_entry += run;
                cur_len += 1;
            }
        } else {
            let sparse = br.read_bit()?;
            for _ in 0..entries {
                if sparse {
                    if br.read_bit()? {
                        lengths.push(u8::try_from(br.read_u32(5)? + 1).unwrap_or(0));
                    } else {
                        lengths.push(0);
                    }
                } else {
                    lengths.push(u8::try_from(br.read_u32(5)? + 1).unwrap_or(0));
                }
            }
        }

        let (nodes, single_entry) = build_huffman_tree(&lengths)?;

        let lookup_type = u8::try_from(br.read_u32(4)?).unwrap_or(0);
        let vq = match lookup_type {
            0 => None,
            1 | 2 => {
                let min_val = float32_unpack(br.read_u32(32)?);
                let delta_val = float32_unpack(br.read_u32(32)?);
                if !min_val.is_finite() || !delta_val.is_finite() {
                    return Err(Error::invalid("Vorbis codebook VQ values are non-finite"));
                }
                let value_bits = br.read_u32(4)? + 1;
                let sequence_p = br.read_bit()?;
                let lookup_values = if lookup_type == 1 {
                    if dimensions == 0 {
                        0
                    } else {
                        lookup1_values(entries, dimensions)
                    }
                } else {
                    entries
                        .checked_mul(dimensions)
                        .ok_or_else(|| Error::limit("Vorbis VQ lookup size overflow"))?
                };
                if lookup_values > MAX_CODEBOOK_ENTRIES {
                    return Err(Error::limit("Vorbis VQ multiplicands exceed cap"));
                }
                total_multiplicands = total_multiplicands
                    .checked_add(lookup_values)
                    .ok_or_else(|| Error::limit("Vorbis VQ multiplicands overflow"))?;
                if total_multiplicands > MAX_TOTAL_CODEBOOK_ENTRIES {
                    return Err(Error::limit(
                        "Vorbis cumulative VQ multiplicands exceed cap",
                    ));
                }
                if lookup_values == 0 && dimensions > 0 {
                    return Err(Error::invalid("Vorbis VQ lookup has no values"));
                }
                let mut multiplicands = Vec::new();
                multiplicands
                    .try_reserve_exact(lookup_values)
                    .map_err(|_| Error::limit("failed to allocate Vorbis VQ table"))?;
                for _ in 0..lookup_values {
                    multiplicands.push(br.read_u32(value_bits)?);
                }
                Some(VqInfo {
                    lookup_type,
                    min_val,
                    delta_val,
                    sequence_p,
                    lookup_values: lookup_values.max(1),
                    multiplicands,
                })
            }
            _ => return Err(Error::invalid("invalid Vorbis codebook lookup type")),
        };

        books.push(Codebook {
            dimensions,
            nodes,
            single_entry,
            vq,
        });
    }
    Ok(books)
}

type HuffTree = (Vec<HuffNode>, Option<(u32, u8)>);

/// Builds a canonical Vorbis Huffman decode tree (spec §3.2.1).
/// Assigns the lexicographically lowest unoccupied node at depth `len`
/// for each used entry in index order.
#[allow(
    clippy::too_many_lines,
    reason = "iterative leftmost-slot canonical Huffman tree builder with backtracking"
)]
fn build_huffman_tree(lengths: &[u8]) -> Result<HuffTree> {
    let mut used = 0_usize;
    let mut single = None;
    for (idx, &len) in lengths.iter().enumerate() {
        if len > 0 {
            used += 1;
            single = Some((u32::try_from(idx).unwrap_or(0), len));
        }
    }
    if used == 0 {
        return Ok((Vec::new(), Some((0, 0))));
    }
    if used == 1 {
        return Ok((Vec::new(), single));
    }
    // Kraft equality: a complete prefix code over depth <=32 sums to 2^32.
    // Underspecified trees are invalid (Vorbis I §3.2.1) and would make the
    // builder allocate unbounded backtracking nodes on crafted headers.
    let mut kraft: u64 = 0;
    for &len_u8 in lengths {
        let len = u32::from(len_u8);
        if len == 0 {
            continue;
        }
        if len > 32 {
            return Err(Error::invalid("Vorbis codeword length > 32"));
        }
        kraft += 1_u64 << (32 - len);
        if kraft > (1_u64 << 32) {
            return Err(Error::invalid("Vorbis overspecified Huffman tree"));
        }
    }
    if kraft != (1_u64 << 32) {
        return Err(Error::invalid("Vorbis underspecified Huffman tree"));
    }

    let mut nodes = vec![HuffNode {
        entry: -1,
        left: u32::MAX,
        right: u32::MAX,
        full: false,
    }];
    let mut path: Vec<usize> = Vec::with_capacity(32);

    for (idx, &len_u8) in lengths.iter().enumerate() {
        let len = usize::from(len_u8);
        if len == 0 {
            continue;
        }
        if len > 32 {
            return Err(Error::invalid("Vorbis codeword length > 32"));
        }
        if nodes[0].full {
            return Err(Error::invalid("Vorbis overspecified Huffman tree"));
        }
        path.clear();
        let mut cur = 0_usize;
        let mut depth = 0_usize;
        loop {
            let is_leaf_slot = nodes[cur].left == u32::MAX && nodes[cur].right == u32::MAX;
            if depth == len {
                if !is_leaf_slot || nodes[cur].full {
                    // Backtrack up `path` until we find an ancestor whose right branch is open.
                    let mut found = false;
                    while let Some(parent) = path.pop() {
                        depth -= 1;
                        if nodes[parent].left as usize == cur {
                            let r_idx = nodes[parent].right;
                            if r_idx == u32::MAX {
                                let new_idx = u32::try_from(nodes.len()).map_err(|_| {
                                    Error::limit("Vorbis Huffman tree exceeded u32 nodes")
                                })?;
                                nodes.push(HuffNode {
                                    entry: -1,
                                    left: u32::MAX,
                                    right: u32::MAX,
                                    full: false,
                                });
                                nodes[parent].right = new_idx;
                                path.push(parent);
                                cur = new_idx as usize;
                                depth += 1;
                                found = true;
                                break;
                            } else if !nodes[r_idx as usize].full {
                                path.push(parent);
                                cur = r_idx as usize;
                                depth += 1;
                                found = true;
                                break;
                            }
                        }
                        cur = parent;
                    }
                    if !found {
                        return Err(Error::invalid("Vorbis overspecified Huffman tree"));
                    }
                    continue;
                }
                nodes[cur].entry = i32::try_from(idx).unwrap_or(0);
                nodes[cur].full = true;
                break;
            }
            // Prefer left (0) over right (1); descend only into non-full non-leaf nodes.
            let left_idx = nodes[cur].left;
            if left_idx == u32::MAX {
                let new_idx = u32::try_from(nodes.len())
                    .map_err(|_| Error::limit("Vorbis Huffman tree exceeded u32 nodes"))?;
                nodes.push(HuffNode {
                    entry: -1,
                    left: u32::MAX,
                    right: u32::MAX,
                    full: false,
                });
                nodes[cur].left = new_idx;
                path.push(cur);
                cur = new_idx as usize;
                depth += 1;
            } else if !nodes[left_idx as usize].full {
                path.push(cur);
                cur = left_idx as usize;
                depth += 1;
            } else {
                let right_idx = nodes[cur].right;
                if right_idx == u32::MAX {
                    let new_idx = u32::try_from(nodes.len())
                        .map_err(|_| Error::limit("Vorbis Huffman tree exceeded u32 nodes"))?;
                    nodes.push(HuffNode {
                        entry: -1,
                        left: u32::MAX,
                        right: u32::MAX,
                        full: false,
                    });
                    nodes[cur].right = new_idx;
                    path.push(cur);
                    cur = new_idx as usize;
                    depth += 1;
                } else if !nodes[right_idx as usize].full {
                    path.push(cur);
                    cur = right_idx as usize;
                    depth += 1;
                } else {
                    return Err(Error::invalid("Vorbis overspecified Huffman tree"));
                }
            }
        }
        // Propagate subtree fullness back up to the root.
        while let Some(parent) = path.pop() {
            let l = nodes[parent].left;
            let r = nodes[parent].right;
            let l_full = l != u32::MAX && nodes[l as usize].full;
            let r_full = r != u32::MAX && nodes[r as usize].full;
            if l_full && r_full {
                nodes[parent].full = true;
            } else {
                break;
            }
        }
    }
    Ok((nodes, None))
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "initial floor(entries^(1/dim)) refined by exact checked integer powers"
)]
fn lookup1_values(entries: usize, dimensions: usize) -> usize {
    let mut r = (entries as f64).powf(1.0 / (dimensions as f64)).floor() as usize;
    while pow_checked(r + 1, dimensions).is_some_and(|v| v <= entries) {
        r += 1;
    }
    while r > 0 && pow_checked(r, dimensions).is_none_or(|v| v > entries) {
        r -= 1;
    }
    r
}

fn pow_checked(base: usize, exp: usize) -> Option<usize> {
    let mut acc = 1_usize;
    for _ in 0..exp {
        acc = acc.checked_mul(base)?;
    }
    Some(acc)
}

/// Vorbis I `float32_unpack` (spec §9.2.2).
fn float32_unpack(x: u32) -> f32 {
    let mut mantissa = f64::from(x & 0x001F_FFFF);
    let sign = x & 0x8000_0000;
    let exponent = i32::try_from((x & 0x7FE0_0000) >> 21).unwrap_or(0) - 788;
    if sign != 0 {
        mantissa = -mantissa;
    }
    #[allow(clippy::cast_possible_truncation)]
    {
        (mantissa * 2_f64.powi(exponent)) as f32
    }
}

#[allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    reason = "Floor0 and Floor1 setup header parser from Vorbis I §6.2/§7.2"
)]
fn parse_floors(br: &mut BitReaderLsb<'_>, num_books: usize) -> Result<Vec<Floor>> {
    let count = br.read_u32(6)? as usize + 1;
    let mut floors = Vec::new();
    for _ in 0..count {
        let kind = br.read_u32(16)?;
        match kind {
            0 => {
                let order = br.read_u32(8)? as usize;
                let rate = br.read_u32(16)?;
                let bark_map_size = br.read_u32(16)? as usize;
                if order == 0 || rate == 0 || bark_map_size == 0 {
                    return Err(Error::invalid("Vorbis Floor0 order/rate/bark map is zero"));
                }
                let amp_bits = br.read_u32(6)?;
                let amp_offset = br.read_u32(8)? as f32;
                let num_floor_books = br.read_u32(4)? as usize + 1;
                let mut books = Vec::with_capacity(num_floor_books);
                for _ in 0..num_floor_books {
                    let b = br.read_u32(8)? as usize;
                    if b >= num_books {
                        return Err(Error::invalid("Vorbis Floor0 book index OOB"));
                    }
                    books.push(b);
                }
                floors.push(Floor::Floor0 {
                    order,
                    rate,
                    bark_map_size,
                    amp_bits,
                    amp_offset,
                    books,
                });
            }
            1 => {
                let partitions = br.read_u32(5)? as usize;
                let mut partition_class_list = Vec::with_capacity(partitions);
                let mut max_class = 0_usize;
                for _ in 0..partitions {
                    let cls = br.read_u32(4)? as usize;
                    max_class = max_class.max(cls);
                    partition_class_list.push(cls);
                }
                let class_count = if partitions == 0 { 0 } else { max_class + 1 };
                let mut class_dimensions = Vec::with_capacity(class_count);
                let mut class_subclasses = Vec::with_capacity(class_count);
                let mut class_masterbooks = Vec::with_capacity(class_count);
                let mut subclass_books = Vec::with_capacity(class_count);
                for _ in 0..class_count {
                    class_dimensions.push(br.read_u32(3)? as usize + 1);
                    let subs = br.read_u32(2)? as usize;
                    class_subclasses.push(subs);
                    let master = if subs != 0 {
                        let m = br.read_u32(8)? as usize;
                        if m >= num_books {
                            return Err(Error::invalid("Vorbis Floor1 masterbook OOB"));
                        }
                        m
                    } else {
                        0
                    };
                    class_masterbooks.push(master);
                    let mut sb = Vec::with_capacity(1 << subs);
                    for _ in 0..(1 << subs) {
                        let b = i32::try_from(br.read_u32(8)?).unwrap_or(0) - 1;
                        if b >= 0 && b.cast_unsigned() as usize >= num_books {
                            return Err(Error::invalid("Vorbis Floor1 subclass book OOB"));
                        }
                        sb.push(b);
                    }
                    subclass_books.push(sb);
                }
                let multiplier = i32::try_from(br.read_u32(2)?).unwrap_or(0) + 1;
                let rangebits = br.read_u32(4)?;
                let mut x_list = vec![0_i32, 1_i32 << rangebits];
                for &cls in &partition_class_list {
                    for _ in 0..class_dimensions[cls] {
                        if x_list.len() >= 65 {
                            return Err(Error::invalid("Vorbis Floor1 x_list exceeds 65 points"));
                        }
                        x_list.push(i32::try_from(br.read_u32(rangebits)?).unwrap_or(0));
                    }
                }
                let mut x_sorted_order: Vec<usize> = (0..x_list.len()).collect();
                x_sorted_order.sort_by_key(|&i| x_list[i]);
                let mut low_neighbor = vec![0_usize; x_list.len()];
                let mut high_neighbor = vec![0_usize; x_list.len()];
                for i in 2..x_list.len() {
                    let mut lo = 0_usize;
                    let mut hi = 1_usize;
                    for j in 0..i {
                        if x_list[j] < x_list[i] && x_list[j] > x_list[lo] {
                            lo = j;
                        }
                        if x_list[j] > x_list[i] && x_list[j] < x_list[hi] {
                            hi = j;
                        }
                    }
                    low_neighbor[i] = lo;
                    high_neighbor[i] = hi;
                }
                floors.push(Floor::Floor1 {
                    partitions,
                    partition_class_list,
                    class_dimensions,
                    class_subclasses,
                    class_masterbooks,
                    subclass_books,
                    multiplier,
                    x_list,
                    x_sorted_order,
                    low_neighbor,
                    high_neighbor,
                });
            }
            _ => return Err(Error::invalid("invalid Vorbis floor type")),
        }
    }
    Ok(floors)
}

fn parse_residues(br: &mut BitReaderLsb<'_>, num_books: usize) -> Result<Vec<Residue>> {
    let count = br.read_u32(6)? as usize + 1;
    let mut residues = Vec::new();
    for _ in 0..count {
        let kind = u8::try_from(br.read_u32(16)?).unwrap_or(255);
        if kind > 2 {
            return Err(Error::invalid("invalid Vorbis residue type"));
        }
        let begin = br.read_u32(24)? as usize;
        let end = br.read_u32(24)? as usize;
        let partition_size = br.read_u32(24)? as usize + 1;
        let classifications = br.read_u32(6)? as usize + 1;
        let classbook = br.read_u32(8)? as usize;
        if classbook >= num_books {
            return Err(Error::invalid("Vorbis residue classbook OOB"));
        }
        let mut cascade = Vec::with_capacity(classifications);
        for _ in 0..classifications {
            let low = br.read_u32(3)?;
            let high = if br.read_bit()? { br.read_u32(5)? } else { 0 };
            cascade.push((high << 3) | low);
        }
        let mut books = Vec::with_capacity(classifications);
        for &c in &cascade {
            let mut stage_books = [-1_i32; 8];
            for (bit, slot) in stage_books.iter_mut().enumerate() {
                if (c & (1_u32 << bit)) != 0 {
                    let b = br.read_u32(8)? as usize;
                    if b >= num_books {
                        return Err(Error::invalid("Vorbis residue stage book OOB"));
                    }
                    *slot = i32::try_from(b).unwrap_or(-1);
                }
            }
            books.push(stage_books);
        }
        residues.push(Residue {
            kind,
            begin,
            end,
            partition_size,
            classifications,
            classbook,
            books,
        });
    }
    Ok(residues)
}

fn parse_mappings(
    br: &mut BitReaderLsb<'_>,
    channels: usize,
    num_floors: usize,
    num_residues: usize,
) -> Result<Vec<Mapping>> {
    let count = br.read_u32(6)? as usize + 1;
    let mut mappings = Vec::new();
    let ch_bits = ilog(i32::try_from(channels).unwrap_or(1) - 1);
    for _ in 0..count {
        if br.read_u32(16)? != 0 {
            return Err(Error::invalid("invalid Vorbis mapping type"));
        }
        let submaps = if br.read_bit()? {
            br.read_u32(4)? as usize + 1
        } else {
            1
        };
        let mut coupling_mag = Vec::new();
        let mut coupling_ang = Vec::new();
        if br.read_bit()? {
            let steps = br.read_u32(8)? as usize + 1;
            for _ in 0..steps {
                let mag = if ch_bits == 0 {
                    0
                } else {
                    br.read_u32(ch_bits)? as usize
                };
                let ang = if ch_bits == 0 {
                    0
                } else {
                    br.read_u32(ch_bits)? as usize
                };
                if mag == ang || mag >= channels || ang >= channels {
                    return Err(Error::invalid("invalid Vorbis coupling step"));
                }
                coupling_mag.push(mag);
                coupling_ang.push(ang);
            }
        }
        if br.read_u32(2)? != 0 {
            return Err(Error::invalid("non-zero Vorbis mapping reserved field"));
        }
        let mut mux = vec![0_usize; channels];
        if submaps > 1 {
            for slot in &mut mux {
                let m = br.read_u32(4)? as usize;
                if m >= submaps {
                    return Err(Error::invalid("Vorbis mapping mux exceeds submaps"));
                }
                *slot = m;
            }
        }
        let mut submap_floor = Vec::with_capacity(submaps);
        let mut submap_residue = Vec::with_capacity(submaps);
        for _ in 0..submaps {
            let _discard = br.read_u32(8)?;
            let f = br.read_u32(8)? as usize;
            let r = br.read_u32(8)? as usize;
            if f >= num_floors || r >= num_residues {
                return Err(Error::invalid("Vorbis submap floor/residue OOB"));
            }
            submap_floor.push(f);
            submap_residue.push(r);
        }
        mappings.push(Mapping {
            submaps,
            coupling_mag,
            coupling_ang,
            mux,
            submap_floor,
            submap_residue,
        });
    }
    Ok(mappings)
}

fn parse_modes(br: &mut BitReaderLsb<'_>, num_mappings: usize) -> Result<Vec<Mode>> {
    let count = br.read_u32(6)? as usize + 1;
    let mut modes = Vec::with_capacity(count);
    for _ in 0..count {
        let blockflag = br.read_bit()?;
        if br.read_u32(16)? != 0 || br.read_u32(16)? != 0 {
            return Err(Error::invalid("invalid Vorbis mode window/transform type"));
        }
        let mapping = br.read_u32(8)? as usize;
        if mapping >= num_mappings {
            return Err(Error::invalid("Vorbis mode mapping index OOB"));
        }
        modes.push(Mode { blockflag, mapping });
    }
    Ok(modes)
}

#[allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    reason = "Floor0 and Floor1 packet decoding from Vorbis I §6.2/§7.2"
)]
fn decode_floor(floor: &Floor, books: &[Codebook], br: &mut BitReaderLsb<'_>) -> Result<FloorData> {
    match floor {
        Floor::Floor0 {
            order,
            amp_bits,
            amp_offset,
            books: fbooks,
            ..
        } => {
            let Ok(amp_raw) = br.read_u32(*amp_bits) else {
                return Ok(FloorData::None);
            };
            if amp_raw == 0 {
                return Ok(FloorData::None);
            }
            let max_amp = ((1_u64 << amp_bits) - 1) as f32;
            let amp = (amp_raw as f32) / max_amp * *amp_offset;
            let book_bits = ilog(i32::try_from(fbooks.len()).unwrap_or(1));
            let book_idx = if book_bits == 0 {
                0
            } else {
                br.read_u32(book_bits)? as usize
            };
            let &cb_idx = fbooks
                .get(book_idx)
                .ok_or_else(|| Error::invalid("Vorbis Floor0 book selection OOB"))?;
            let cb = &books[cb_idx];
            let mut tmp = Vec::new();
            tmp.try_reserve_exact(cb.dimensions.max(1))
                .map_err(|_| Error::limit("failed to allocate Vorbis Floor0 VQ scratch"))?;
            tmp.resize(cb.dimensions.max(1), 0.0);
            let mut lsp = Vec::new();
            lsp.try_reserve_exact(*order)
                .map_err(|_| Error::limit("failed to allocate Vorbis Floor0 LSP buffer"))?;
            let mut last = 0.0_f32;
            while lsp.len() < *order {
                cb.decode_vq_into(br, &mut tmp)?;
                for &v in tmp.iter().take(*order - lsp.len()) {
                    lsp.push(v + last);
                }
                if let Some(&l) = lsp.last() {
                    last = l;
                }
            }
            Ok(FloorData::F0 { amp, lsp })
        }
        Floor::Floor1 {
            partitions,
            partition_class_list,
            class_dimensions,
            class_subclasses,
            class_masterbooks,
            subclass_books,
            multiplier,
            x_list,
            low_neighbor,
            high_neighbor,
            ..
        } => {
            if !br.read_bit()? {
                return Ok(FloorData::None);
            }
            let range = match multiplier {
                1 => 256_i32,
                2 => 128,
                3 => 86,
                _ => 64,
            };
            let bits = ilog(range - 1);
            let mut y = vec![0_i32; x_list.len()];
            y[0] = i32::try_from(br.read_u32(bits)?).unwrap_or(0);
            y[1] = i32::try_from(br.read_u32(bits)?).unwrap_or(0);
            let mut offset = 2_usize;
            for &cls in &partition_class_list[..*partitions] {
                let cdim = class_dimensions[cls];
                let cbits = class_subclasses[cls];
                let csub = (1_u32 << cbits) - 1;
                let mut cval = 0_u32;
                if cbits > 0 {
                    cval = books[class_masterbooks[cls]].decode_scalar(br)?;
                }
                for _ in 0..cdim {
                    let book = subclass_books[cls][(cval & csub) as usize];
                    cval >>= cbits;
                    if book >= 0 {
                        let cb_ref = &books[book.cast_unsigned() as usize];
                        let v = cb_ref.decode_scalar(br)?;
                        y[offset] = i32::try_from(v).unwrap_or(0);
                    } else {
                        y[offset] = 0;
                    }
                    offset += 1;
                }
            }

            // Reconstruct final y values and step2_flag (spec §7.2.4).
            let mut step2_flag = vec![false; x_list.len()];
            step2_flag[0] = true;
            step2_flag[1] = true;
            let mut final_y = vec![0_i32; x_list.len()];
            final_y[0] = y[0];
            final_y[1] = y[1];
            for i in 2..x_list.len() {
                let lo = low_neighbor[i];
                let hi = high_neighbor[i];
                let predicted =
                    render_point(x_list[lo], final_y[lo], x_list[hi], final_y[hi], x_list[i]);
                let val = y[i];
                let highroom = range - predicted;
                let lowroom = predicted;
                let room = highroom.min(lowroom) * 2;
                if val != 0 {
                    step2_flag[lo] = true;
                    step2_flag[hi] = true;
                    step2_flag[i] = true;
                    if val >= room {
                        final_y[i] = if highroom > lowroom {
                            val - lowroom + predicted
                        } else {
                            predicted - val + highroom - 1
                        };
                    } else if val & 1 != 0 {
                        final_y[i] = predicted - ((val + 1) >> 1);
                    } else {
                        final_y[i] = predicted + (val >> 1);
                    }
                } else {
                    step2_flag[i] = false;
                    final_y[i] = predicted;
                }
            }
            Ok(FloorData::F1 {
                y: final_y,
                step2_flag,
            })
        }
    }
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Vorbis I §6.2.3 Bark-scale LSP synthesis uses bounded f32/index arithmetic"
)]
fn render_floor(floor: &Floor, data: &FloorData, curve: &mut [f32]) {
    curve.fill(0.0);
    match (floor, data) {
        (
            Floor::Floor0 {
                rate,
                bark_map_size,
                amp_offset,
                ..
            },
            FloorData::F0 { amp, lsp },
        ) => {
            let n = curve.len();
            let bms = *bark_map_size as f32;
            let rate_f = *rate as f32;
            let bark = |f: f32| {
                13.1 * (0.000_74 * f).atan() + 2.24 * (0.000_000_018_5 * f * f).atan() + 0.000_1 * f
            };
            let max_bark = bark(0.5 * rate_f);
            for (i, slot) in curve.iter_mut().enumerate() {
                let b_raw = bark(rate_f * (i as f32) / (2.0 * n as f32)) * bms / max_bark;
                let map_i = (b_raw.floor() as usize).min(bark_map_size.saturating_sub(1));
                let omega = std::f32::consts::PI * (map_i as f32) / bms;
                let cos_w = omega.cos();
                let mut p = 0.5_f32;
                let mut q = 0.5_f32;
                for (j, &l) in lsp.iter().enumerate() {
                    let term = (cos_w - l.cos()) * 2.0;
                    if j % 2 == 0 {
                        q *= term * term;
                    } else {
                        p *= term * term;
                    }
                }
                if lsp.len() % 2 == 1 {
                    p *= 1.0 - cos_w * cos_w;
                    q *= 0.25;
                } else {
                    p *= 1.0 - cos_w;
                    q *= 1.0 + cos_w;
                }
                let lin = (p + q).sqrt().max(1e-30);
                let db = *amp / lin - *amp_offset;
                *slot = (0.115_129_25_f32 * db).exp();
            }
        }
        (
            Floor::Floor1 {
                multiplier,
                x_list,
                x_sorted_order,
                ..
            },
            FloorData::F1 { y, step2_flag },
        ) => {
            let n = curve.len();
            let mut hx = 0_i32;
            let mut hy = 0_i32;
            let mut lx = 0_i32;
            let mut ly = y[0] * *multiplier;
            for &idx in &x_sorted_order[1..] {
                if step2_flag[idx] {
                    hx = x_list[idx];
                    hy = y[idx] * *multiplier;
                    render_line(lx, ly, hx, hy, curve, n);
                    lx = hx;
                    ly = hy;
                }
            }
            if let Ok(hx_usize) = usize::try_from(hx)
                && hx_usize < n
            {
                render_line(hx, hy, i32::try_from(n).unwrap_or(0), hy, curve, n);
            }
        }
        _ => {}
    }
}

fn render_point(x0: i32, y0: i32, x1: i32, y1: i32, x: i32) -> i32 {
    let dy = i64::from(y1) - i64::from(y0);
    let adx = i64::from(x1) - i64::from(x0);
    let err = dy.abs() * (i64::from(x) - i64::from(x0));
    let off = if adx > 0 { err / adx } else { 0 };
    let result = if dy < 0 {
        i64::from(y0) - off
    } else {
        i64::from(y0) + off
    };
    i32::try_from(result).unwrap_or(if result < 0 { i32::MIN } else { i32::MAX })
}

fn render_line(x0: i32, y0: i32, x1: i32, y1: i32, out: &mut [f32], n: usize) {
    let dy = y1 - y0;
    let adx = (x1 - x0).max(1);
    let ady = dy.abs();
    let base = dy / adx;
    let sy = if dy < 0 { base - 1 } else { base + 1 };
    let ady_rem = ady - base.abs() * adx;
    let mut x = x0;
    let mut y = y0;
    let mut err = 0_i32;
    if let Ok(xi) = usize::try_from(x)
        && xi < n
    {
        let idx = usize::try_from(y.clamp(0, 255)).unwrap_or(0);
        out[xi] = FLOOR1_INVERSE_DB_TABLE[idx];
    }
    while x + 1 < x1 && (x + 1) < i32::try_from(n).unwrap_or(i32::MAX) {
        x += 1;
        err += ady_rem;
        if err >= adx {
            err -= adx;
            y += sy;
        } else {
            y += base;
        }
        if let Ok(xi) = usize::try_from(x)
            && xi < n
        {
            let idx = usize::try_from(y.clamp(0, 255)).unwrap_or(0);
            out[xi] = FLOOR1_INVERSE_DB_TABLE[idx];
        }
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "Vorbis I §8.6 residue 0/1/2 multi-pass partition loop"
)]
fn decode_residue(
    res: &Residue,
    books: &[Codebook],
    br: &mut BitReaderLsb<'_>,
    half: usize,
    ch_list: &[usize],
    do_not_decode: &[bool],
    spectrum: &mut [Vec<f32>],
) -> Result<()> {
    let ch_count = ch_list.len();
    let max_pos = if res.kind == 2 {
        half.saturating_mul(ch_count)
    } else {
        half
    };
    let begin = res.begin.min(max_pos);
    let end = res.end.min(max_pos);
    let n_to_read = end.saturating_sub(begin);
    if n_to_read == 0 || res.partition_size == 0 {
        return Ok(());
    }
    if res.kind == 2 && do_not_decode.iter().all(|&skip| skip) {
        return Ok(());
    }
    let classbook = &books[res.classbook];
    let classwords_per_word = classbook.dimensions.max(1);
    let part_read = n_to_read / res.partition_size;
    if part_read == 0 {
        return Ok(());
    }
    let active_ch = if res.kind == 2 { 1 } else { ch_count };
    let row_len = part_read
        .checked_add(classwords_per_word)
        .ok_or_else(|| Error::limit("Vorbis residue partition count overflow"))?;
    let total_cls = active_ch
        .checked_mul(row_len)
        .ok_or_else(|| Error::limit("Vorbis residue classification table overflow"))?;
    if total_cls
        .checked_mul(std::mem::size_of::<usize>())
        .is_none_or(|bytes| bytes > crate::model::MAX_PACKET_BYTES)
    {
        return Err(Error::limit(
            "Vorbis residue classification table exceeds cap",
        ));
    }
    let mut classifications = Vec::new();
    classifications
        .try_reserve_exact(total_cls)
        .map_err(|_| Error::limit("failed to allocate Vorbis residue classification table"))?;
    classifications.resize(total_cls, 0_usize);
    // Bound total VQ component work: a crafted book with dimension 65535
    // would otherwise force hundreds of millions of component decodes from
    // one small packet (per-partition cost is max(partition_size, dim)).
    let max_dim = res
        .books
        .iter()
        .flatten()
        .filter(|&&idx| idx >= 0)
        .map(|&idx| books[idx.cast_unsigned() as usize].dimensions)
        .max()
        .unwrap_or(0);
    let worst_per_partition = res.partition_size.max(max_dim);
    let work = 8_usize
        .checked_mul(active_ch)
        .and_then(|w| w.checked_mul(part_read))
        .and_then(|w| w.checked_mul(worst_per_partition));
    match work {
        Some(w) if w <= 16_777_216 => {}
        _ => return Err(Error::limit("Vorbis residue VQ work exceeds cap")),
    }
    let mut tmp = Vec::new();

    for pass in 0..8_usize {
        let mut p = 0_usize;
        while p < part_read {
            if pass == 0 {
                for (c, &skip) in do_not_decode.iter().enumerate() {
                    if res.kind == 2 && c > 0 {
                        break;
                    }
                    if res.kind != 2 && skip {
                        continue;
                    }
                    let mut cw = classbook.decode_scalar(br)? as usize;
                    for d in (0..classwords_per_word).rev() {
                        let cls = cw % res.classifications;
                        cw /= res.classifications;
                        classifications[c * row_len + p + d] = cls;
                    }
                }
            }
            for _cw in 0..classwords_per_word {
                if p >= part_read {
                    break;
                }
                for c in 0..active_ch {
                    if res.kind != 2 && do_not_decode[c] {
                        continue;
                    }
                    let cls = classifications[c * row_len + p];
                    let book_idx = res.books[cls][pass];
                    if book_idx < 0 {
                        continue;
                    }
                    let cb = &books[book_idx.cast_unsigned() as usize];
                    let dim = cb.dimensions.max(1);
                    let offset = begin + p * res.partition_size;
                    if tmp.len() < dim {
                        tmp.try_reserve_exact(dim - tmp.len())
                            .map_err(|_| Error::limit("failed to allocate Vorbis VQ scratch"))?;
                    }
                    tmp.resize(dim, 0.0);
                    match res.kind {
                        0 => {
                            let step = res.partition_size / dim;
                            let target = &mut spectrum[ch_list[c]];
                            for i in 0..step {
                                cb.decode_vq_into(br, &mut tmp)?;
                                for (j, &val) in tmp.iter().enumerate().take(dim) {
                                    let idx = offset + i + j * step;
                                    if idx < half {
                                        target[idx] += val;
                                    }
                                }
                            }
                        }
                        1 => {
                            let target = &mut spectrum[ch_list[c]];
                            let mut i = 0_usize;
                            while i < res.partition_size {
                                cb.decode_vq_into(br, &mut tmp)?;
                                for (j, &val) in tmp.iter().enumerate().take(dim) {
                                    let idx = offset + i + j;
                                    if idx < half {
                                        target[idx] += val;
                                    }
                                }
                                i += dim;
                            }
                        }
                        _ => {
                            let mut i = 0_usize;
                            while i < res.partition_size {
                                cb.decode_vq_into(br, &mut tmp)?;
                                for (j, &val) in tmp.iter().enumerate().take(dim) {
                                    let pos = offset + i + j;
                                    let target_ch = ch_list[pos % ch_count];
                                    let bin = pos / ch_count;
                                    if bin < half {
                                        spectrum[target_ch][bin] += val;
                                    }
                                }
                                i += dim;
                            }
                        }
                    }
                }
                p += 1;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::build_huffman_tree;

    #[test]
    fn underspecified_codebook_is_rejected() {
        // Two length-32 leaves occupy 2^-31 of the code space: Kraft << 1.
        assert!(build_huffman_tree(&[32, 32]).is_err());
    }

    #[test]
    fn overspecified_codebook_is_rejected() {
        assert!(build_huffman_tree(&[1, 1, 1]).is_err());
    }

    #[test]
    fn complete_codebook_builds() {
        assert!(build_huffman_tree(&[2, 2, 2, 2]).is_ok());
        assert!(build_huffman_tree(&[1, 2, 2]).is_ok());
    }
}
