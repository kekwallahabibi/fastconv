//! Fixed-order predictors and LPC residual computation (RFC 9639, section
//! 9.2.5). All predictor arithmetic is `i64`.

/// Computes residuals for a fixed predictor of the given `order` (0..=4).
///
/// The warmup samples (the first `order` samples) are written verbatim by
/// the caller and are not part of the residual vector.
pub(crate) fn fixed_residuals(samples: &[i32], order: usize) -> Vec<i64> {
    let mut residuals = Vec::with_capacity(samples.len().saturating_sub(order));
    for index in order..samples.len() {
        let sample = i64::from(samples[index]);
        let predicted = match order {
            0 => 0_i64,
            1 => i64::from(samples[index - 1]),
            2 => 2 * i64::from(samples[index - 1]) - i64::from(samples[index - 2]),
            3 => {
                3 * i64::from(samples[index - 1]) - 3 * i64::from(samples[index - 2])
                    + i64::from(samples[index - 3])
            }
            _ => {
                4 * i64::from(samples[index - 1]) - 6 * i64::from(samples[index - 2])
                    + 4 * i64::from(samples[index - 3])
                    - i64::from(samples[index - 4])
            }
        };
        residuals.push(sample - predicted);
    }
    residuals
}

/// Applies the LPC shift to a `Σ coefficient * sample` accumulator.
///
/// RFC 9639 reconstructs a sample as `accumulator >> shift` (an arithmetic
/// shift, rounding toward negative infinity), so the encoder must not round
/// to nearest: any rounding difference is a decode error, not a quality
/// trade-off. A negative shift is a plain left shift.
pub(crate) fn apply_lpc_shift(accumulator: i64, shift: i32) -> i64 {
    match shift {
        positive if positive > 0 => accumulator >> positive,
        negative if negative < 0 => accumulator << (-negative),
        _ => accumulator,
    }
}

/// Computes residuals for quantized LPC `coefficients` and `shift`.
pub(crate) fn lpc_residuals(samples: &[i32], coefficients: &[i64], shift: i32) -> Vec<i64> {
    let order = coefficients.len();
    let mut residuals = Vec::with_capacity(samples.len().saturating_sub(order));
    for index in order..samples.len() {
        let mut accumulator = 0_i64;
        for (lag, coefficient) in coefficients.iter().enumerate() {
            accumulator += coefficient * i64::from(samples[index - 1 - lag]);
        }
        let predicted = apply_lpc_shift(accumulator, shift);
        residuals.push(i64::from(samples[index]) - predicted);
    }
    residuals
}

#[cfg(test)]
mod tests {
    use super::apply_lpc_shift;

    #[test]
    fn lpc_shift_matches_rfc9639_appendix_d3() {
        // Appendix D.3 reconstructs 303 >> 2 = 75 and 38 >> 2 = 9; rounding
        // to nearest would give 76 and 10.
        assert_eq!(apply_lpc_shift(303, 2), 75);
        assert_eq!(apply_lpc_shift(38, 2), 9);
        assert_eq!(apply_lpc_shift(-1, 1), -1);
        assert_eq!(apply_lpc_shift(3, 0), 3);
        assert_eq!(apply_lpc_shift(1, -2), 4);
    }
}
