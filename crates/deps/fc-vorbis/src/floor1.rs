//! Floor 1 spectral envelope (Vorbis I §7.2).
//!
//! The setup used here has two partitions of eight points each (plus the
//! fixed endpoints at bins 0 and 256), a single class per partition with no
//! subclasses, and multiplier 1 so curve values map directly onto the
//! 256-entry inverse-dB table. Encoding mirrors the decoder synthesis:
//! desired curve values are chosen from the spectrum envelope, converted to
//! packet offsets against the neighbour-predicted value, and Huffman coded
//! with the floor subbook. The rendered curve amplitude per bin is then
//! reproduced exactly so residue normalization matches the decoder.

use std::io;

use crate::bitpack::BitWriter;
use crate::codebook::Codebook;

/// Floor1 rangebits: X coordinates are 8-bit values (0..=256).
pub const RANGEBITS: u32 = 8;
/// Floor1 multiplier (curve values are used unscaled).
pub const MULTIPLIER: i32 = 1;
/// Packet value range for multiplier 1.
pub const RANGE: i32 = 256;
/// X coordinates in list order: endpoints first, then partition 0, then
/// partition 1 (eight points each). The list order matters because decoder
/// neighbours are searched among earlier entries only.
pub const X_LIST: [u32; 18] = [
    0, 256, 4, 8, 12, 20, 28, 40, 56, 72, 96, 120, 144, 168, 192, 216, 240, 252,
];
/// Points contributed by each partition (one class of this dimension each).
pub const CLASS_DIMENSION: usize = 8;
/// Number of partitions in the setup.
pub const PARTITIONS: usize = 2;
/// Headroom applied to the per-region peak when choosing curve values.
const ENVELOPE_HEADROOM: f32 = 2.0;

/// Amplitude of curve index `index` (0..=255) from the inverse-dB table
/// (Vorbis I §9.2.1): `10^((index - 255) * 7/256)`, with index 255 == 1.0.
#[must_use]
pub fn amp_from_index(index: i32) -> f32 {
    let clamped = index.clamp(0, 255);
    10.0_f32.powf(crate::bitpack::f32_from_i32(clamped - 255) * (7.0 / 256.0))
}

/// Curve index (0..=255) whose table amplitude is closest to `amp`.
#[must_use]
pub fn index_from_amp(amp: f32) -> i32 {
    if amp <= 0.0 || !amp.is_finite() {
        return 0;
    }
    let value = 255.0 + amp.log10() * (256.0 / 7.0);
    let rounded = value.round();
    if rounded <= 0.0 {
        0
    } else if rounded >= 255.0 {
        255
    } else {
        crate::bitpack::i32_from_f32(rounded)
    }
}

/// Sorted-by-X list indices, for envelope region computation.
fn sorted_indices() -> [usize; 18] {
    let mut order = [0_usize; 18];
    for (slot, index) in order.iter_mut().enumerate() {
        *index = slot;
    }
    order.sort_by_key(|&index| X_LIST[index]);
    order
}

/// Low/high neighbour list indices for point `x` among earlier points.
fn neighbors(x: usize) -> (usize, usize) {
    let bound = X_LIST[x];
    let mut low_index = 0_usize;
    let mut low_value = 0_u32;
    let mut high_index = 0_usize;
    let mut high_value = u32::MAX;
    for (index, &value) in X_LIST.iter().enumerate().take(x) {
        if value > low_value && value < bound {
            low_value = value;
            low_index = index;
        }
        if value < high_value && value > bound {
            high_value = value;
            high_index = index;
        }
    }
    (low_index, high_index)
}

/// Linear prediction at `x` from neighbour points (Vorbis I §7.2.3).
fn render_point(x0: u32, y0: i32, x1: u32, y1: i32, x: u32) -> i32 {
    let dy = y1 - y0;
    let adx = (x1 - x0).cast_signed();
    if adx == 0 {
        return y0;
    }
    let err = dy.unsigned_abs() * (x - x0);
    let off = err / adx.unsigned_abs();
    if dy < 0 {
        y0 - off.cast_signed()
    } else {
        y0 + off.cast_signed()
    }
}

/// Inverts one Floor1 synthesis step: packet offset `val` that makes the
/// decoder land on `desired` given neighbour prediction `predicted`.
fn invert_step(desired: i32, predicted: i32) -> u32 {
    if desired == predicted {
        return 0;
    }
    let highroom = RANGE - predicted;
    let lowroom = predicted;
    let min_room = highroom.min(lowroom);
    if desired > predicted {
        let diff = desired - predicted;
        if diff < min_room {
            (2 * diff).cast_unsigned()
        } else {
            // Uses the `val >= room` branch with highroom > lowroom, which
            // yields val == desired.
            u32::try_from(desired).unwrap_or(0)
        }
    } else {
        let diff = predicted - desired;
        if diff <= min_room {
            (2 * diff - 1).cast_unsigned()
        } else {
            // Uses the `val >= room` branch with lowroom >= highroom, which
            // yields val == RANGE - 1 - desired.
            u32::try_from(RANGE - 1 - desired).unwrap_or(0)
        }
    }
}

/// Chooses desired curve values (list order) from a spectrum.
fn desired_values(coeff: &[f32]) -> [i32; 18] {
    let n2 = coeff.len();
    let order = sorted_indices();
    let mut desired = [0_i32; 18];
    let mut carried_amp = 0.0_f32;
    for (sorted_pos, &list_index) in order.iter().enumerate() {
        let x = X_LIST[list_index];
        let lo = if sorted_pos == 0 {
            0_usize
        } else {
            let prev_x = X_LIST[order[sorted_pos - 1]];
            usize::try_from(u32::midpoint(prev_x, x)).unwrap_or(0)
        };
        let hi = if sorted_pos + 1 < order.len() {
            let next_x = X_LIST[order[sorted_pos + 1]];
            usize::try_from(u32::midpoint(x, next_x)).unwrap_or(0)
        } else {
            n2
        };
        let lo_capped = lo.min(n2);
        let hi_capped = hi.min(n2);
        let mut peak = 0.0_f32;
        if hi_capped > lo_capped {
            for &value in &coeff[lo_capped..hi_capped] {
                peak = peak.max(value.abs());
            }
            // A region that exists but is silent lowers the curve; only
            // regions beyond the spectrum (short blocks) carry the last
            // measured peak forward.
            carried_amp = peak;
        }
        let amp = carried_amp * ENVELOPE_HEADROOM;
        desired[list_index] = index_from_amp(amp);
    }
    desired
}

/// Reproduces the decoder curve amplitudes for the given packet values.
/// `amps` must have one entry per spectral bin; unused floors fill zeros.
fn render_curve(desired: &[i32; 18], vals: &[u32; 18], amps: &mut [f32]) {
    let n = amps.len();
    // Step 1 flags.
    let mut flags = [false; 18];
    flags[0] = true;
    flags[1] = true;
    for i in 2..18 {
        if vals[i] != 0 {
            let (low, high) = neighbors(i);
            flags[low] = true;
            flags[high] = true;
            flags[i] = true;
        }
    }
    // Step 2: piecewise-linear rendering over flagged points in X order.
    let order = sorted_indices();
    let mut lx = 0_u32;
    let mut ly = desired[order[0]].clamp(0, 255) * MULTIPLIER;
    let mut hx = 0_u32;
    let mut hy = ly;
    let mut first = true;
    for &index in &order {
        if !flags[index] {
            continue;
        }
        let target_y = desired[index].clamp(0, 255) * MULTIPLIER;
        let target_x = X_LIST[index];
        if first {
            // The X=0 endpoint anchors the curve; later anchors render lines.
            lx = target_x;
            ly = target_y;
            hx = target_x;
            hy = target_y;
            first = false;
            continue;
        }
        hy = target_y;
        hx = target_x;
        render_line(lx, ly, hx, hy, amps);
        lx = hx;
        ly = hy;
    }
    if (hx as usize) < n {
        render_line(hx, hy, u32::try_from(n).unwrap_or(u32::MAX), hy, amps);
    }
}

/// Bresenham line rendering identical to the decoder (Vorbis I §7.2.3).
fn render_line(x0: u32, y0: i32, x1: u32, y1: i32, v: &mut [f32]) {
    let n = v.len();
    if x0 as usize >= n {
        return;
    }
    let dy = y1 - y0;
    let adx = (x1 - x0).cast_signed();
    if adx <= 0 {
        if let Some(slot) = v.get_mut(x0 as usize) {
            *slot = amp_from_index(y0);
        }
        return;
    }
    let base = dy / adx;
    let mut y = y0;
    let sy = if dy < 0 { base - 1 } else { base + 1 };
    let ady = dy.abs() - base.abs() * adx;
    if let Some(slot) = v.get_mut(x0 as usize) {
        *slot = amp_from_index(y);
    }
    let x_begin = x0 as usize + 1;
    let x_end = (x1 as usize).min(n);
    if x_begin > x_end {
        return;
    }
    let mut err: i32 = 0;
    for slot in &mut v[x_begin..x_end] {
        err += ady;
        y += if err >= adx {
            err -= adx;
            sy
        } else {
            base
        };
        *slot = amp_from_index(y);
    }
}

/// Encodes one channel's Floor1 curve into `writer` and fills `amps` with
/// the exact decoder curve amplitudes. A silent spectrum writes the unused
/// flag and zeroes `amps`.
///
/// # Errors
///
/// Returns an error if growing the packet buffer fails.
pub fn encode_channel(
    writer: &mut BitWriter,
    coeff: &[f32],
    subbook: &Codebook,
    amps: &mut [f32],
) -> io::Result<()> {
    for slot in amps.iter_mut() {
        *slot = 0.0;
    }
    let silent = coeff.iter().all(|&value| value == 0.0);
    if silent {
        return writer.write_bit(false);
    }
    writer.write_bit(true)?;
    let desired = desired_values(coeff);
    // Packet offsets via the neighbour prediction chain (list order).
    let mut vals = [0_u32; 18];
    let mut final_y = [0_i32; 18];
    final_y[0] = desired[0];
    final_y[1] = desired[1];
    for i in 2..18 {
        let (low, high) = neighbors(i);
        let predicted = render_point(
            X_LIST[low],
            final_y[low],
            X_LIST[high],
            final_y[high],
            X_LIST[i],
        );
        vals[i] = invert_step(desired[i], predicted);
        final_y[i] = desired[i];
    }
    // First two values are raw range_bits fields (8 bits for multiplier 1).
    writer.write_bits(u32::try_from(desired[0]).unwrap_or(0), 8)?;
    writer.write_bits(u32::try_from(desired[1]).unwrap_or(0), 8)?;
    for &val in &vals[2..] {
        subbook.write_entry(writer, val)?;
    }
    render_curve(&desired, &vals, amps);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Forward Floor1 step 1 (decoder side) used to verify inversion.
    fn forward_step1(desired_vals: &[u32; 18], y0: i32, y1: i32) -> [i32; 18] {
        let range = RANGE;
        let mut flags = [false; 18];
        let mut final_y = [0_i32; 18];
        flags[0] = true;
        flags[1] = true;
        final_y[0] = y0;
        final_y[1] = y1;
        for i in 2..18 {
            let (low, high) = neighbors(i);
            let predicted = render_point(
                X_LIST[low],
                final_y[low],
                X_LIST[high],
                final_y[high],
                X_LIST[i],
            );
            let val = desired_vals[i].cast_signed();
            let highroom = range - predicted;
            let lowroom = predicted;
            if val != 0 {
                let room = 2 * highroom.min(lowroom);
                flags[low] = true;
                flags[high] = true;
                flags[i] = true;
                final_y[i] = if val >= room {
                    if highroom > lowroom {
                        val - lowroom + predicted
                    } else {
                        predicted - val + highroom - 1
                    }
                } else if val & 1 == 1 {
                    predicted - (val + 1) / 2
                } else {
                    predicted + val / 2
                };
            } else {
                final_y[i] = predicted;
            }
        }
        let _ = flags;
        final_y
    }

    #[test]
    fn invert_step_roundtrips_all_desired_values() {
        // Deterministic sweep over predictions and desired values.
        for predicted in [0_i32, 1, 64, 100, 127, 128, 200, 254, 255] {
            for desired in (0..=255_i32).step_by(7) {
                let clamped_desired = desired.clamp(0, 255);
                let val = invert_step(clamped_desired, predicted);
                // Forward-decode this single value.
                let range = RANGE;
                let highroom = range - predicted;
                let lowroom = predicted;
                let v = val.cast_signed();
                let decoded = if v == 0 {
                    predicted
                } else {
                    let room = 2 * highroom.min(lowroom);
                    if v >= room {
                        if highroom > lowroom {
                            v - lowroom + predicted
                        } else {
                            predicted - v + highroom - 1
                        }
                    } else if v & 1 == 1 {
                        predicted - (v + 1) / 2
                    } else {
                        predicted + v / 2
                    }
                };
                assert_eq!(
                    decoded, clamped_desired,
                    "predicted {predicted} desired {clamped_desired} val {val} -> {decoded}"
                );
            }
        }
    }

    #[test]
    fn encode_then_forward_decode_recovers_desired() {
        // Build a spectrum with a peak near bin 40.
        let mut coeff = vec![0.0_f32; 1024];
        coeff[40] = 0.8;
        coeff[41] = -0.3;
        coeff[8] = 0.2;
        let desired = desired_values(&coeff);
        // Invert in list order exactly like encode_channel.
        let mut vals = [0_u32; 18];
        let mut final_y = [0_i32; 18];
        final_y[0] = desired[0];
        final_y[1] = desired[1];
        for i in 2..18 {
            let (low, high) = neighbors(i);
            let predicted = render_point(
                X_LIST[low],
                final_y[low],
                X_LIST[high],
                final_y[high],
                X_LIST[i],
            );
            vals[i] = invert_step(desired[i], predicted);
            final_y[i] = desired[i];
        }
        let decoded = forward_step1(&vals, desired[0], desired[1]);
        assert_eq!(decoded, desired);
        // Curve rendering must be positive around the peak and tiny far away.
        let mut amps = vec![0.0_f32; 1024];
        render_curve(&desired, &vals, &mut amps);
        assert!(
            amps[40] > amps[200] * 4.0,
            "peak amp {} vs tail {}",
            amps[40],
            amps[200]
        );
        assert!(amps.iter().all(|&amp| amp > 0.0));
    }

    #[test]
    fn amp_index_roundtrip_is_monotonic() {
        let mut previous = 0.0_f32;
        for index in 0..=255_i32 {
            let amp = amp_from_index(index);
            assert!(amp >= previous);
            previous = amp;
            assert_eq!(index_from_amp(amp), index, "index {index}");
        }
    }
}
