//! Adaptive FIR prediction, mirroring the ALAC decoder's reconstruction.
//!
//! The decoder starts from the transmitted coefficients, reconstructs samples
//! with a short difference warm-up, and then adapts the coefficients sample by
//! sample from the sign of each residual. The encoder computes residuals by
//! running that same reconstruction forward, so the coeffs it simulates are
//! exactly the coeffs the decoder will hold for every sample.

/// Predictor order transmitted in every compressed element.
pub const ORDER: usize = 4;
/// Predictor quantization shift (coefficients are scaled by `1 << SHIFT`).
pub const SHIFT: u32 = 9;
/// Initial FIR coefficients, in transmitted order. Encodes the classic
/// second-order extrapolator `2*x[-1] - x[-2]` at the transmitted scale; the
/// per-sample adaptation then tracks the signal within the frame.
pub const INITIAL_COEFFS: [i32; ORDER] = [2 * (1 << SHIFT), -(1 << SHIFT), 0, 0];

/// Computes the residuals a decoder needs to reconstruct `target` exactly.
///
/// `bits` is the coded sample width (bit depth, plus one for a channel-pair
/// element); reconstructed samples are clipped to that signed width exactly
/// as the decoder clips them.
pub fn residuals(target: &[i32], bits: u32) -> Option<Vec<i32>> {
    let mut coeffs = INITIAL_COEFFS;
    let mut out = Vec::new();
    out.try_reserve_exact(target.len()).ok()?;
    out.resize(target.len(), 0);
    let clip_bits = 32_u32.saturating_sub(bits);
    let clip = |value: i32| -> i32 { (value.wrapping_shl(clip_bits)) >> clip_bits };

    for (i, &sample) in target.iter().enumerate() {
        let residual = if i == 0 {
            sample
        } else if i <= ORDER {
            // Warm-up: the decoder adds the previous reconstructed sample.
            sample.wrapping_sub(target[i - 1])
        } else {
            let past0 = target[i - ORDER - 1];
            let window = &target[i - ORDER..i];
            let sum = coeffs
                .iter()
                .rev()
                .zip(window.iter())
                .fold(0_i32, |acc, (&coeff, &past)| {
                    acc.wrapping_add(coeff.wrapping_mul(past.wrapping_sub(past0)))
                });
            let rounding = (1_i32 << SHIFT) >> 1;
            let prediction = (sum.wrapping_add(rounding)) >> SHIFT;
            // The decoder clips the sum; every target value here is inside
            // the coded width, so the unclipped difference reconstructs it.
            let residual = sample.wrapping_sub(past0).wrapping_sub(prediction);
            debug_assert_eq!(
                clip(residual.wrapping_add(past0).wrapping_add(prediction)),
                sample
            );
            adapt(&mut coeffs, past0, window, residual);
            residual
        };
        out[i] = residual;
    }
    Some(out)
}

/// Advances the coefficients exactly as the decoder does after a main-loop
/// sample with a non-zero residual.
fn adapt(coeffs: &mut [i32; ORDER], past0: i32, window: &[i32], residual: i32) {
    if residual == 0 {
        return;
    }
    let mut remaining = residual;
    for (j, (coeff, &sample)) in coeffs.iter_mut().rev().zip(window.iter()).enumerate() {
        let diff = past0.wrapping_sub(sample);
        let sign = diff.signum();
        let weight = 1 + i32::try_from(j).unwrap_or(0);
        if residual > 0 {
            *coeff = coeff.wrapping_sub(sign);
            remaining =
                remaining.wrapping_sub(weight.wrapping_mul((sign.wrapping_mul(diff)) >> SHIFT));
            if remaining <= 0 {
                break;
            }
        } else {
            *coeff = coeff.wrapping_add(sign);
            remaining =
                remaining.wrapping_sub(weight.wrapping_mul(((-sign).wrapping_mul(diff)) >> SHIFT));
            if remaining >= 0 {
                break;
            }
        }
    }
}
