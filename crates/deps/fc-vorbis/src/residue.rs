//! Residue type 2 encoding (Vorbis I §8.5): interleaved channel vectors in
//! partitions, classified per partition, coded in two passes (coarse and
//! fine scalar books). Packet order mirrors the decoder exactly: for each
//! pass, for each group of partitions sharing a classword, the classword
//! (first pass only) followed by that group's partition data.

use std::io;

use crate::bitpack::BitWriter;
use crate::codebook::Codebook;

/// Partition size in interleaved residue elements.
pub const PARTITION_SIZE: usize = 32;
/// Partitions sharing one classword (the classbook dimension).
pub const PARTS_PER_CLASSWORD: usize = 4;
/// Partition classifications: 0 = silent (no pass), 1 = coarse only,
/// 2 = coarse + fine.
pub const CLASSIFICATIONS: usize = 3;

/// Classification of one partition from its coarse/fine elements.
fn classify(coarse: &[i32], fine: &[i32]) -> usize {
    let any_coarse = coarse.iter().any(|&value| value != 0);
    let any_fine = fine.iter().any(|&value| value != 0);
    match (any_coarse, any_fine) {
        (_, true) => 2,
        (true, false) => 1,
        (false, false) => 0,
    }
}

/// Classword packing: first partition is the most significant digit.
fn classword(classes: &[usize]) -> u32 {
    let mut code = 0_u32;
    for &class in classes {
        let digit = u32::try_from(class).unwrap_or(0);
        code = code * u32::try_from(CLASSIFICATIONS).unwrap_or(1) + digit;
    }
    code
}

/// Codebooks and level offsets used by [`encode`].
pub struct ResidueBooks<'a> {
    /// Coarse (pass 0) scalar book.
    pub coarse_book: &'a Codebook,
    /// Fine (pass 1) scalar book.
    pub fine_book: &'a Codebook,
    /// Partition classification book.
    pub class_book: &'a Codebook,
    /// Coarse level `k` is stored as entry `k + coarse_offset`.
    pub coarse_offset: i32,
    /// Fine level `r` is stored as entry `r + fine_offset`.
    pub fine_offset: i32,
}

/// Encodes interleaved coarse/fine residue vectors into `writer`.
/// Both slices have the same length (a multiple of [`PARTITION_SIZE`]).
///
/// # Errors
///
/// Returns an error if growing the packet buffer fails or the vectors are
/// not partition-aligned.
pub fn encode(
    writer: &mut BitWriter,
    books: &ResidueBooks<'_>,
    coarse_values: &[i32],
    fine_values: &[i32],
) -> io::Result<()> {
    let coarse_book = books.coarse_book;
    let fine_book = books.fine_book;
    let class_book = books.class_book;
    let coarse_offset = books.coarse_offset;
    let fine_offset = books.fine_offset;
    let parts_per_classword = usize::from(class_book.dimensions()).max(1);
    if coarse_values.len() != fine_values.len()
        || !coarse_values.len().is_multiple_of(PARTITION_SIZE)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "residue vectors must be partition-aligned",
        ));
    }
    let partitions = coarse_values.len() / PARTITION_SIZE;
    if partitions == 0 {
        return Ok(());
    }
    let mut classes = Vec::new();
    classes.try_reserve(partitions).map_err(io::Error::from)?;
    for part in 0..partitions {
        let start = part * PARTITION_SIZE;
        let end = start + PARTITION_SIZE;
        let coarse = coarse_values.get(start..end).unwrap_or(&[]);
        let fine = fine_values.get(start..end).unwrap_or(&[]);
        classes.push(classify(coarse, fine));
    }

    for pass in 0..2_usize {
        for group_start in (0..partitions).step_by(parts_per_classword) {
            let group_end = (group_start + parts_per_classword).min(partitions);
            if pass == 0 {
                let group_classes = classes.get(group_start..group_end).unwrap_or(&[]);
                // A trailing group can hold fewer partitions than the classbook
                // dimension; the decoder still reads a full classword and uses
                // only the leading digits, so pad the missing ones with class 0.
                let mut digits = [0_usize; PARTS_PER_CLASSWORD];
                for (slot, &class) in digits.iter_mut().zip(group_classes) {
                    *slot = class;
                }
                class_book.write_entry(writer, classword(&digits))?;
            }
            for part in group_start..group_end {
                let class = classes.get(part).copied().unwrap_or(0);
                let use_pass = (pass == 0 && class >= 1) || (pass == 1 && class >= 2);
                if !use_pass {
                    continue;
                }
                let start = part * PARTITION_SIZE;
                let end = start + PARTITION_SIZE;
                if pass == 0 {
                    let max_entry = i32::try_from(coarse_book.entries()).unwrap_or(i32::MAX) - 1;
                    for &value in coarse_values.get(start..end).unwrap_or(&[]) {
                        let entry = value.saturating_add(coarse_offset);
                        let clamped = entry.clamp(0, max_entry);
                        coarse_book.write_entry(writer, u32::try_from(clamped).unwrap_or(0))?;
                    }
                } else {
                    let max_entry = i32::try_from(fine_book.entries()).unwrap_or(i32::MAX) - 1;
                    for &value in fine_values.get(start..end).unwrap_or(&[]) {
                        let entry = value.saturating_add(fine_offset);
                        let clamped = entry.clamp(0, max_entry);
                        fine_book.write_entry(writer, u32::try_from(clamped).unwrap_or(0))?;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Writes the residue setup fields (after the 16-bit type) into a setup
/// bitstream: begin/end, partition size, classifications, classbook, cascade
/// masks, then per-class pass book numbers.
///
/// # Errors
///
/// Returns an error if growing the setup buffer fails.
pub fn write_setup(
    writer: &mut BitWriter,
    residue_end: u32,
    class_book: u32,
    coarse_book: u32,
    fine_book: u32,
) -> io::Result<()> {
    writer.write_bits(0, 24)?; // residue_begin
    writer.write_bits(residue_end, 24)?;
    writer.write_bits(u32::try_from(PARTITION_SIZE - 1).unwrap_or(0), 24)?; // partition_size - 1
    writer.write_bits(u32::try_from(CLASSIFICATIONS - 1).unwrap_or(0), 6)?; // classifications - 1
    writer.write_bits(class_book, 8)?;
    // Cascade masks: class 0 unused, class 1 pass 0, class 2 passes 0+1.
    writer.write_bits(0, 3)?;
    writer.write_bit(false)?; // no high cascade bits
    writer.write_bits(1, 3)?;
    writer.write_bit(false)?;
    writer.write_bits(3, 3)?;
    writer.write_bit(false)?;
    // Book numbers per used cascade bit (book 0 is reserved by decoders).
    writer.write_bits(coarse_book, 8)?; // class 1, pass 0
    writer.write_bits(coarse_book, 8)?; // class 2, pass 0
    writer.write_bits(fine_book, 8)?; // class 2, pass 1
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_partitions_by_content() {
        assert_eq!(classify(&[0, 0], &[0, 0]), 0);
        assert_eq!(classify(&[1, 0], &[0, 0]), 1);
        assert_eq!(classify(&[0, 0], &[0, -1]), 2);
        assert_eq!(classify(&[3], &[2]), 2);
    }

    #[test]
    fn classword_orders_first_partition_most_significant() {
        // Digits [2, 0, 1] in base 3 -> 2*9 + 0*3 + 1 = 19.
        assert_eq!(classword(&[2, 0, 1]), 19);
        assert_eq!(classword(&[0, 0, 0, 0]), 0);
    }
}
