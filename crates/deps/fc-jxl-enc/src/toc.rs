//! Frame Table-of-Contents (TOC) writer (ISO/IEC 18181-1 Annex A).

use crate::bit_writer::{BitWriter, U2s};
use crate::error::{EncodeError, Result};

const TOC_ENTRY_CODERS: [U2s; 4] = [
    U2s::Bits(10),
    U2s::BitsOffset { n: 14, off: 1024 },
    U2s::BitsOffset { n: 22, off: 17_408 },
    U2s::BitsOffset {
        n: 30,
        off: 4_211_712,
    },
];

/// Maximum number of TOC entries allowed by `fc-jxl-enc` (`2^20`).
pub const MAX_TOC_ENTRIES: usize = 1 << 20;

/// Writes a non-permuted frame TOC covering `section_sizes` in normative order,
/// zero-padded to byte boundaries before and after the entry array.
///
/// # Errors
/// Returns [`EncodeError`] if `section_sizes` exceeds [`MAX_TOC_ENTRIES`], any
/// section exceeds the 30-bit `u2S` ceiling, or the bit writer hits a limit.
pub fn write_toc(bw: &mut BitWriter, section_sizes: &[usize]) -> Result<()> {
    if section_sizes.is_empty() || section_sizes.len() > MAX_TOC_ENTRIES {
        return Err(EncodeError::LimitExceeded("TOC entry count"));
    }
    bw.write_bool(false); // permuted = false
    bw.zero_pad_to_byte();
    for &size in section_sizes {
        let len = u32::try_from(size)
            .map_err(|_| EncodeError::UnrepresentableValue("TOC section size"))?;
        bw.write_u2s(len, &TOC_ENTRY_CODERS)?;
    }
    bw.zero_pad_to_byte();
    bw.check()
}
