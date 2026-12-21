//! LPC coefficient analysis (Levinson-Durbin) and quantization.
//!
//! Coefficients are fitted by Levinson-Durbin on the sample autocorrelation
//! in `f64`, then quantized to 15, 12 or 10 bits with a shift searched from
//! the largest value downwards, so every quantized coefficient fits its
//! signed precision range.

/// Quantized LPC coefficients ready to write into a subframe.
pub(crate) struct LpcCoefficientSet {
    /// Bits per coefficient (1..=15; the value 15 is stored as 14 so the
    /// reserved all-ones precision code is never emitted).
    pub precision: u32,
    /// Shift applied to the accumulator (see `predict::apply_lpc_shift`).
    pub shift: i32,
    /// Quantized coefficient for each lag, oldest lag first.
    pub coefficients: Vec<i64>,
}

/// Candidate LPC orders tried by the encoder.
pub(crate) const CANDIDATE_ORDERS: [usize; 10] = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32];

/// Analyzes `samples` at `order` and returns quantized coefficients.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "autocorrelation is computed in f64 and quantized coefficients fit i64 by construction"
)]
pub(crate) fn analyze(samples: &[i32], order: usize) -> LpcCoefficientSet {
    if order == 0 || samples.len() <= order {
        return LpcCoefficientSet {
            precision: 15,
            shift: 0,
            coefficients: vec![0; order],
        };
    }
    let signal: Vec<f64> = samples.iter().map(|&sample| f64::from(sample)).collect();
    // Autocorrelation r[0..=order].
    let mut autocorrelation = vec![0.0_f64; order + 1];
    for lag in 0..=order {
        let mut sum = 0.0_f64;
        for index in lag..signal.len() {
            sum += signal[index] * signal[index - lag];
        }
        autocorrelation[lag] = sum;
    }
    if autocorrelation[0] == 0.0 || !autocorrelation[0].is_finite() {
        return LpcCoefficientSet {
            precision: 15,
            shift: 0,
            coefficients: vec![0; order],
        };
    }
    // Levinson-Durbin recursion.
    let mut coefficients = vec![0.0_f64; order];
    let mut error = autocorrelation[0];
    for level in 0..order {
        let lag = level + 1;
        let mut accumulator = autocorrelation[lag];
        for index in 0..level {
            accumulator -= coefficients[index] * autocorrelation[lag - 1 - index];
        }
        if error == 0.0 || !error.is_finite() {
            break;
        }
        let reflection = accumulator / error;
        if !reflection.is_finite() {
            break;
        }
        let previous = coefficients.clone();
        for index in 0..level {
            coefficients[index] = previous[index] - reflection * previous[level - 1 - index];
        }
        coefficients[level] = reflection;
        error *= 1.0 - reflection * reflection;
        if error <= 0.0 {
            break;
        }
    }
    quantize(&coefficients)
}

/// Quantizes floating-point coefficients: tries precisions 15, 12, 10 in
/// order and, within each, the largest shift in 0..=15 for which every
/// `round(coefficient * 2^shift)` fits the signed precision range.
/// Negative shifts are never emitted: although the format allows them,
/// some decoders reject them, and the zero-coefficient fallback remains
/// valid without them.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "coefficient range is checked in f64 before conversion to i64"
)]
fn quantize(coefficients: &[f64]) -> LpcCoefficientSet {
    let zero_set = || LpcCoefficientSet {
        precision: 15,
        shift: 0,
        coefficients: vec![0; coefficients.len()],
    };
    if coefficients.iter().all(|value| *value == 0.0) {
        return zero_set();
    }
    for precision in [15_u32, 12, 10] {
        let minimum = f64::from(-(1_i32 << (precision - 1)));
        let maximum = f64::from((1_i32 << (precision - 1)) - 1);
        for shift in (0_i32..=15).rev() {
            let scale = 2.0_f64.powi(shift);
            let mut quantized = Vec::with_capacity(coefficients.len());
            let mut fits = true;
            for &coefficient in coefficients {
                let rounded = (coefficient * scale).round();
                if !rounded.is_finite() || rounded < minimum || rounded > maximum {
                    fits = false;
                    break;
                }
                quantized.push(rounded as i64);
            }
            if fits {
                return LpcCoefficientSet {
                    precision,
                    shift,
                    coefficients: quantized,
                };
            }
        }
    }
    zero_set()
}
