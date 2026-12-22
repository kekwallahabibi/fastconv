//! Codec setup: codebook construction from the quantizer step, and the
//! identification/comment/setup header packets (Vorbis I §4.2, §5).
//!
//! The setup is intentionally small: two modes (short/long), one mapping
//! with a single submap and no coupling steps, one Floor1, and one Residue2
//! with two passes. Codebook order is fixed: floor subbook, residue
//! classbook, coarse book, fine book.

use std::io;

use crate::bitpack::BitWriter;
use crate::codebook::Codebook;
use crate::floor1;
use crate::residue;

/// Index of the floor1 scalar subbook.
pub const FLOOR_BOOK: u32 = 0;
/// Index of the residue classbook.
pub const CLASS_BOOK: u32 = 1;
/// Index of the coarse (pass 0) residue book.
pub const COARSE_BOOK: u32 = 2;
/// Index of the fine (pass 1) residue book.
pub const FINE_BOOK: u32 = 3;
/// Coarse/fine split factor: fine values cover `[-SPLIT/2, SPLIT/2)`.
pub const SPLIT: i32 = 8;
/// Fine value bound (`SPLIT / 2`).
pub const FINE_BOUND: i32 = SPLIT / 2;
/// Largest normalized magnitude `|coeff| / floor_amp` the books cover.
const MAX_NORMALIZED: f32 = 16.0;

/// Blocksize exponents `(short, long)` for a sample rate.
#[must_use]
pub fn blocksize_exponents(sample_rate: u32) -> (u32, u32) {
    if sample_rate < 16_000 {
        (7, 10)
    } else {
        (8, 11)
    }
}

/// Fully built codec setup for one encoder instance.
pub struct CodecSetup {
    /// Audio channels.
    pub channels: usize,
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// Short blocksize exponent.
    pub bs0_exp: u32,
    /// Long blocksize exponent.
    pub bs1_exp: u32,
    /// Short blocksize in samples.
    pub bs0: usize,
    /// Long blocksize in samples.
    pub bs1: usize,
    /// Floor1 offset subbook.
    pub floor_book: Codebook,
    /// Residue classbook.
    pub class_book: Codebook,
    /// Coarse residue book.
    pub coarse_book: Codebook,
    /// Fine residue book.
    pub fine_book: Codebook,
    /// Coarse level bound Q0 (entries are `2*Q0+1`).
    pub coarse_bound: i32,
    /// Fine step actually decoded (after packed-float round-trip).
    pub fine_step: f32,
}

impl CodecSetup {
    /// Builds codebooks for the given quantizer `step` (fine resolution in
    /// floor-amplitude units).
    ///
    /// # Errors
    ///
    /// Returns an error if a codebook reservation fails.
    pub fn build(channels: usize, sample_rate: u32, step: f32) -> io::Result<Self> {
        let (bs0_exp, bs1_exp) = blocksize_exponents(sample_rate);
        let bs0 = 1_usize << bs0_exp;
        let bs1 = 1_usize << bs1_exp;

        // Floor subbook: packet offsets 0..256, decaying weights.
        let floor_weights: Vec<f64> = (0..256)
            .map(|value| {
                let v = f64::from(u32::try_from(value).unwrap_or(u32::MAX));
                (1.0 + v).powf(-1.3)
            })
            .collect();
        let floor_book = Codebook::scalar(1, &floor_weights)?;

        // Residue classbook: all base-3 classwords over 4 partitions.
        let class_weights: Vec<f64> = (0..81)
            .map(|code| {
                let probs = [0.55_f64, 0.15, 0.30];
                let mut weight = 1.0_f64;
                let mut remaining = code;
                for _ in 0..residue::PARTS_PER_CLASSWORD {
                    let digit = remaining % 3;
                    remaining /= 3;
                    weight *= probs.get(digit).copied().unwrap_or(0.1);
                }
                weight
            })
            .collect();
        let class_book = Codebook::scalar(
            u16::try_from(residue::PARTS_PER_CLASSWORD).unwrap_or(4),
            &class_weights,
        )?;

        // Fine book: values rem * step, rem in [-FINE_BOUND, FINE_BOUND].
        let fine_entries = usize::try_from(2 * FINE_BOUND + 1).unwrap_or(9);
        let fine_weights: Vec<f64> = (0..fine_entries)
            .map(|entry| {
                let level = i32::try_from(entry).unwrap_or(i32::MAX) - FINE_BOUND;
                (-f64::from(level.unsigned_abs()) / 1.5).exp()
            })
            .collect();
        let fine_delta = crate::codebook::float32_unpack(crate::codebook::float32_pack(step));
        let fine_min = -crate::bitpack::f32_from_i32(FINE_BOUND) * fine_delta;
        let fine_book = Codebook::vq_scalar_1d(fine_min, fine_delta, fine_entries, &fine_weights)?;

        // Coarse book: values k * (SPLIT * step) covering MAX_NORMALIZED.
        let qmax_fine = (MAX_NORMALIZED / step.max(1e-6)).ceil();
        let coarse_bound_f = (qmax_fine / crate::bitpack::f32_from_i32(SPLIT)).ceil() + 2.0;
        let coarse_bound = crate::bitpack::i32_from_f32(coarse_bound_f.clamp(2.0, 4096.0));
        let coarse_entries = usize::try_from(2 * coarse_bound + 1).unwrap_or(5);
        let tau0 = (f64::from(coarse_bound) * 0.2).max(2.0);
        let coarse_weights: Vec<f64> = (0..coarse_entries)
            .map(|entry| {
                let level = i32::try_from(entry).unwrap_or(i32::MAX) - coarse_bound;
                (-f64::from(level.unsigned_abs()) / tau0).exp()
            })
            .collect();
        let coarse_delta_target = crate::bitpack::f32_from_i32(SPLIT) * fine_delta;
        let coarse_delta =
            crate::codebook::float32_unpack(crate::codebook::float32_pack(coarse_delta_target));
        let coarse_min = -crate::bitpack::f32_from_i32(coarse_bound) * coarse_delta;
        let coarse_book =
            Codebook::vq_scalar_1d(coarse_min, coarse_delta, coarse_entries, &coarse_weights)?;

        Ok(Self {
            channels,
            sample_rate,
            bs0_exp,
            bs1_exp,
            bs0,
            bs1,
            floor_book,
            class_book,
            coarse_book,
            fine_book,
            coarse_bound,
            fine_step: fine_delta,
        })
    }

    /// Identification header packet (30 bytes, Vorbis I §4.2.2).
    #[must_use]
    pub fn ident_packet(&self) -> Vec<u8> {
        let mut packet = Vec::new();
        packet.push(1_u8);
        packet.extend_from_slice(b"vorbis");
        packet.extend_from_slice(&0_u32.to_le_bytes()); // version
        packet.push(u8::try_from(self.channels).unwrap_or(u8::MAX));
        packet.extend_from_slice(&self.sample_rate.to_le_bytes());
        packet.extend_from_slice(&0_u32.to_le_bytes()); // bitrate maximum
        packet.extend_from_slice(&0_u32.to_le_bytes()); // bitrate nominal
        packet.extend_from_slice(&0_u32.to_le_bytes()); // bitrate minimum
        let sizes = u8::try_from((self.bs0_exp & 0x0F) | ((self.bs1_exp & 0x0F) << 4)).unwrap_or(0);
        packet.push(sizes);
        packet.push(1_u8); // framing bit
        packet
    }

    /// Setup header packet (Vorbis I §4.2.4).
    ///
    /// # Errors
    ///
    /// Returns an error if growing the setup buffer fails.
    pub fn setup_packet(&self) -> io::Result<Vec<u8>> {
        let mut writer = BitWriter::with_capacity(4096)?;
        let books = [
            &self.floor_book,
            &self.class_book,
            &self.coarse_book,
            &self.fine_book,
        ];
        writer.write_bits(3, 8)?; // codebooks - 1
        for book in books {
            book.write_setup(&mut writer)?;
        }
        // Time-domain transforms: one placeholder, value 0.
        writer.write_bits(0, 6)?;
        writer.write_bits(0, 16)?;
        // Floors: one Floor1.
        writer.write_bits(0, 6)?;
        writer.write_bits(1, 16)?;
        write_floor1_setup(&mut writer)?;
        // Residues: one Residue2.
        writer.write_bits(0, 6)?;
        writer.write_bits(2, 16)?;
        let residue_end = u32::try_from((self.bs1 / 2) * self.channels).unwrap_or(u32::MAX);
        residue::write_setup(&mut writer, residue_end, CLASS_BOOK, COARSE_BOOK, FINE_BOOK)?;
        // Mappings: one mapping0, single submap, no coupling steps.
        writer.write_bits(0, 6)?;
        writer.write_bits(0, 16)?;
        writer.write_bit(false)?; // submaps flag: one submap
        writer.write_bit(false)?; // coupling flag: none
        writer.write_bits(0, 2)?; // reserved
        writer.write_bits(0, 8)?; // submap discard
        writer.write_bits(FLOOR_INDEX, 8)?;
        writer.write_bits(RESIDUE_INDEX, 8)?;
        // Modes: short (0) and long (1), both mapping 0.
        writer.write_bits(1, 6)?;
        write_mode(&mut writer, false)?;
        write_mode(&mut writer, true)?;
        // Framing bit.
        writer.write_bit(true)?;
        let mut packet = Vec::new();
        packet.push(5_u8);
        packet.extend_from_slice(b"vorbis");
        packet.extend_from_slice(&writer.into_bytes()?);
        Ok(packet)
    }
}

fn write_floor1_setup(writer: &mut BitWriter) -> io::Result<()> {
    writer.write_bits(u32::try_from(floor1::PARTITIONS).unwrap_or(0), 5)?;
    // Partition class list: partition 0 -> class 0, partition 1 -> class 1.
    writer.write_bits(0, 4)?;
    writer.write_bits(1, 4)?;
    // Two identical classes: dimension 8, no subclasses, subbook = floor book.
    for _ in 0..2 {
        writer.write_bits(u32::try_from(floor1::CLASS_DIMENSION - 1).unwrap_or(0), 3)?;
        writer.write_bits(0, 2)?; // subclass_bits = 0 (no masterbook)
        writer.write_bits(FLOOR_BOOK + 1, 8)?; // subbook stored value (book = value-1)
    }
    writer.write_bits(0, 2)?; // multiplier - 1 = 0
    writer.write_bits(floor1::RANGEBITS, 4)?;
    // X coordinates in partition order (list-order interior points).
    for &x in &floor1::X_LIST[2..] {
        writer.write_bits(x, floor1::RANGEBITS)?;
    }
    Ok(())
}

/// Comment header packet (Vorbis I §5.2) with the encoder vendor string
/// plus any validated user comments (`TAG=value` byte strings).
///
/// # Errors
///
/// Returns an error if a length exceeds the 32-bit header fields.
pub(crate) fn comment_packet(comments: &[Vec<u8>]) -> io::Result<Vec<u8>> {
    let invalid = |what: &str| io::Error::new(io::ErrorKind::InvalidData, what);
    let vendor = b"fastconv fc-vorbis";
    let vendor_len = u32::try_from(vendor.len()).map_err(|_| invalid("vendor string too long"))?;
    let comment_count = u32::try_from(comments.len()).map_err(|_| invalid("too many comments"))?;
    // type + "vorbis" + vendor length/data + comment count + framing byte,
    // plus 4 length bytes and the data of every comment.
    let mut total = 1 + 6 + 4 + vendor.len() + 4 + 1;
    for comment in comments {
        let comment_len = u32::try_from(comment.len()).map_err(|_| invalid("comment too long"))?;
        total = total
            .checked_add(4)
            .and_then(|size| size.checked_add(usize::try_from(comment_len).unwrap_or(usize::MAX)))
            .ok_or_else(|| invalid("comment packet too large"))?;
    }
    // Reserve the complete packet once; no copy below can then allocate.
    let mut packet = Vec::new();
    packet.try_reserve_exact(total).map_err(io::Error::from)?;
    // Header prefix is byte-aligned before the bitstream starts.
    packet.push(3_u8);
    packet.extend_from_slice(b"vorbis");
    packet.extend_from_slice(&vendor_len.to_le_bytes());
    packet.extend_from_slice(vendor);
    packet.extend_from_slice(&comment_count.to_le_bytes());
    for comment in comments {
        packet.extend_from_slice(
            &u32::try_from(comment.len())
                .map_err(|_| invalid("comment too long"))?
                .to_le_bytes(),
        );
        packet.extend_from_slice(comment);
    }
    // Framing bit (1), then zero padding to the byte boundary.
    packet.push(1_u8);
    Ok(packet)
}

/// The single floor index referenced by the mapping.
const FLOOR_INDEX: u32 = 0;
/// The single residue index referenced by the mapping.
const RESIDUE_INDEX: u32 = 0;

fn write_mode(writer: &mut BitWriter, long: bool) -> io::Result<()> {
    writer.write_bit(long)?;
    writer.write_bits(0, 16)?; // window type
    writer.write_bits(0, 16)?; // transform type
    writer.write_bits(0, 8) // mapping number
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ident_packet_layout() -> io::Result<()> {
        let setup = CodecSetup::build(2, 44_100, 0.03)?;
        let ident = setup.ident_packet();
        assert_eq!(ident.len(), 30);
        assert_eq!(ident[0], 1);
        assert_eq!(&ident[1..7], b"vorbis");
        assert_eq!(ident[11], 2);
        assert_eq!(
            u32::from_le_bytes(ident[12..16].try_into().unwrap_or([0; 4])),
            44_100
        );
        assert_eq!(ident[28], 0xB8, "bs0=8 low nibble, bs1=11 high nibble");
        assert_eq!(ident[29], 1);
        assert_eq!((setup.bs0, setup.bs1), (256, 2048));
        Ok(())
    }

    #[test]
    fn setup_packet_has_header_and_framing() -> io::Result<()> {
        let setup = CodecSetup::build(2, 44_100, 0.03)?;
        let packet = setup.setup_packet()?;
        assert_eq!(&packet[..7], b"\x05vorbis");
        assert!(
            packet.len() > 100,
            "setup packet too small: {}",
            packet.len()
        );
        Ok(())
    }

    #[test]
    fn comment_packet_roundtrip_fields() -> io::Result<()> {
        let packet = comment_packet(&[b"TITLE=Test".to_vec()])?;
        assert_eq!(&packet[..7], b"\x03vorbis");
        let vendor_len = u32::from_le_bytes(packet[7..11].try_into().unwrap_or([0; 4]));
        assert_eq!(vendor_len, 18);
        Ok(())
    }
}
