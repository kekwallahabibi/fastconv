//! Annex-B NAL splitting, NAL-header decoding and RBSP
//! emulation-prevention removal (H.265 §7.3.1, Annex B).
//!
//! The splitter treats both `00 00 01` and `00 00 00 01` start codes and
//! trims the `zero_byte` prefix of a following start code (trailing zero
//! bytes) from each NAL payload — the same semantics the pipeline remux
//! paths have always used.

use crate::{Error, Result, copy_bytes};

/// Splits Annex-B bytes into NAL units without their start codes. Byte
/// strings without a start code yield no units; empty units are dropped.
#[must_use]
pub fn annex_b_nalus(data: &[u8]) -> Vec<&[u8]> {
    let mut nalus = Vec::new();
    let mut start: Option<usize> = None;
    let mut idx = 0_usize;
    while idx + 2 < data.len() {
        if data[idx] == 0 && data[idx + 1] == 0 && data[idx + 2] == 1 {
            if let Some(from) = start.take() {
                let mut end = idx;
                while end > from && data[end - 1] == 0 {
                    end -= 1;
                }
                if end > from {
                    nalus.push(&data[from..end]);
                }
            }
            start = Some(idx + 3);
            idx += 3;
        } else if data[idx + 2] > 1 {
            // A start code needs `00 00 01` at some offset j. If byte idx+2
            // exceeds 1, no start code can begin at idx, idx+1 or idx+2, so
            // skip all three positions at once. Exact match/slicing semantics
            // are unchanged, only the search stride.
            idx += 3;
        } else {
            idx += 1;
        }
    }
    if let Some(from) = start {
        let mut end = data.len();
        while end > from && data[end - 1] == 0 {
            end -= 1;
        }
        if end > from {
            nalus.push(&data[from..end]);
        }
    }
    nalus
}

/// HEVC `nal_unit_type` from the two-byte NAL header (§7.3.1):
/// `forbidden_zero_bit(1) nal_unit_type(6) nuh_layer_id(6) nuh_temporal_id_plus1(3)`.
#[must_use]
pub fn hevc_nalu_type(nalu: &[u8]) -> Option<u8> {
    let header = *nalu.first()?;
    Some((header >> 1) & 0x3F)
}

/// Removes emulation-prevention bytes: every `00 00 03` becomes `00 00`
/// (§7.3.1). Allocation is fallible.
///
/// # Errors
///
/// Returns [`Error::Allocation`] when the RBSP buffer cannot be reserved.
pub fn strip_emulation_prevention(data: &[u8]) -> Result<Vec<u8>> {
    let mut out: Vec<u8> = Vec::new();
    out.try_reserve_exact(data.len())
        .map_err(|_| Error::Allocation("RBSP buffer"))?;
    let mut zeros = 0_u8;
    for &byte in data {
        if zeros >= 2 && byte == 0x03 {
            zeros = 0;
            continue;
        }
        out.push(byte);
        zeros = if byte == 0 {
            zeros.saturating_add(1)
        } else {
            0
        };
    }
    Ok(out)
}

/// RBSP bytes of one NAL unit (payload past the two-byte header, with
/// emulation prevention removed).
///
/// # Errors
///
/// Returns [`Error::Truncated`] for a NAL shorter than its two-byte header
/// and [`Error::Allocation`] when the RBSP buffer cannot be reserved.
pub fn rbsp_from_nal(nalu: &[u8]) -> Result<Vec<u8>> {
    strip_emulation_prevention(
        nalu.get(2..)
            .ok_or(Error::Truncated("NAL shorter than 2-byte header"))?,
    )
}

/// Splits a length-prefixed sample (AVCC/HVCC style) into NAL views.
/// `length_size` is 1..=4 bytes per prefix.
///
/// # Errors
///
/// Returns [`Error::Truncated`] when a length prefix or payload runs past
/// the sample, [`Error::Invalid`] for a length size outside 1..=4,
/// [`Error::Overflow`] when offsets overflow, and [`Error::Allocation`]
/// when the view list cannot grow.
pub fn length_prefixed_nalus(sample: &[u8], length_size: usize) -> Result<Vec<&[u8]>> {
    if !(1..=4).contains(&length_size) {
        return Err(Error::Invalid("unsupported NALU length size"));
    }
    let mut nalus: Vec<&[u8]> = Vec::new();
    let mut idx = 0_usize;
    while idx < sample.len() {
        let size_bytes = sample
            .get(idx..)
            .ok_or(Error::Truncated("truncated NALU length"))?;
        if size_bytes.len() < length_size {
            return Err(Error::Truncated("truncated NALU length"));
        }
        let mut len: usize = 0;
        for &byte in &size_bytes[..length_size] {
            len = (len << 8) | usize::from(byte);
        }
        idx = idx
            .checked_add(length_size)
            .ok_or(Error::Overflow("NALU length overflow"))?;
        let end = idx
            .checked_add(len)
            .ok_or(Error::Overflow("NALU length overflow"))?;
        let nalu = sample
            .get(idx..end)
            .ok_or(Error::Truncated("truncated NALU payload"))?;
        if !nalu.is_empty() {
            nalus
                .try_reserve(1)
                .map_err(|_| Error::Allocation("NALU view list"))?;
            nalus.push(nalu);
        }
        idx = end;
    }
    Ok(nalus)
}

/// Writes one NAL unit onto `out` preceded by a four-byte Annex-B start code.
pub(crate) fn push_annex_b(out: &mut Vec<u8>, nalu: &[u8]) {
    out.extend_from_slice(&[0, 0, 0, 1]);
    out.extend_from_slice(nalu);
}

/// Fallibly copies one NAL unit (parameter sets are small; the reserve is
/// exact so the copy never aborts the allocator on hostile sizes).
pub(crate) fn copy_nal(nalu: &[u8]) -> Result<Vec<u8>> {
    copy_bytes(nalu, "parameter-set NAL buffer")
}

#[cfg(test)]
mod tests {
    use super::{annex_b_nalus, hevc_nalu_type, strip_emulation_prevention};

    #[test]
    fn splits_three_and_four_byte_start_codes() {
        let data = [
            0, 0, 1, 0x40, 0x01, 0xAA, 0, 0, 0, 1, 0x42, 0x01, 0xBB, 0xCC,
        ];
        let nalus = annex_b_nalus(&data);
        assert_eq!(nalus.len(), 2);
        assert_eq!(nalus[0], &[0x40, 0x01, 0xAA]);
        assert_eq!(nalus[1], &[0x42, 0x01, 0xBB, 0xCC]);
        assert_eq!(hevc_nalu_type(nalus[0]), Some(32));
        assert_eq!(hevc_nalu_type(nalus[1]), Some(33));
        assert_eq!(hevc_nalu_type(&[]), None);
        assert_eq!(annex_b_nalus(&[1, 2, 3]), Vec::<&[u8]>::new());
    }

    #[test]
    fn strips_emulation_prevention_only_after_double_zero() -> Result<(), crate::Error> {
        assert_eq!(
            strip_emulation_prevention(&[0x00, 0x00, 0x03, 0x00, 0x00, 0x03, 0x01])?,
            [0x00, 0x00, 0x00, 0x00, 0x01]
        );
        // A lone 0x03 and a 0x00 0x03 pair are payload, not prevention.
        assert_eq!(
            strip_emulation_prevention(&[0x03, 0x00, 0x03, 0x01])?,
            [0x03, 0x00, 0x03, 0x01]
        );
        Ok(())
    }
}
