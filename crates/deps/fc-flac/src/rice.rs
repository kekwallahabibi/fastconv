//! Partitioned Rice coding of residuals (RFC 9639, section 9.2.6).
//!
//! The partition order (0..=7) and method (Rice with a 4-bit parameter or
//! Rice2 with a 5-bit parameter, each with an escape code) minimizing the
//! exact bit cost are chosen per residual block.

use crate::bitsink::ByteSink;

/// One partition's coding choice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Partition {
    /// Rice/Rice2 parameter for every residual in the partition.
    Param(u32),
    /// Escape: raw two's-complement samples of `width` bits each.
    Escape {
        /// Bits per raw sample (1..=32).
        width: u32,
    },
}

/// The winning partitioned-Rice plan for a residual block.
#[derive(Debug, Clone)]
pub(crate) struct RicePlan {
    /// Partition order; the block is split into `1 << order` partitions.
    pub order: u32,
    /// `true` for Rice2 (5-bit parameter), `false` for Rice (4-bit).
    pub rice2: bool,
    /// Per-partition choices, in order.
    pub partitions: Vec<Partition>,
    /// Exact total bits, selector bits included.
    pub bits: u64,
}

/// Zigzag-maps a signed residual to an unsigned value:
/// `0, -1, 1, -2, 2, ...` becomes `0, 1, 2, 3, 4, ...`.
pub(crate) fn zigzag(residual: i64) -> u64 {
    if residual >= 0 {
        u64::try_from(residual).unwrap_or(0) * 2
    } else {
        u64::try_from(residual.checked_neg().unwrap_or(i64::MAX))
            .unwrap_or(0)
            .saturating_mul(2)
            .saturating_sub(1)
    }
}

/// Smallest width in 1..=32 holding every residual as a signed integer,
/// or 33 when even 32 bits do not suffice. The escape header field is
/// 5 bits wide, so only widths up to 31 can be emitted.
fn escape_width(residuals: &[i64]) -> u32 {
    for width in 1_u32..=32 {
        let limit = 1_i64 << (width - 1);
        if residuals
            .iter()
            .all(|&value| value >= -limit && value < limit)
        {
            return width;
        }
    }
    33
}

/// Splits the residuals of one subframe into `1 << order` partition
/// ranges (RFC 9639, section 9.2.6): every partition holds
/// `block_size >> order` samples of the *block*, except the first, which
/// holds that many minus the `predictor_order` warmup samples written
/// before the residuals. The caller guarantees `block_size` is divisible
/// by `1 << order`, so the ranges tile the residual vector exactly.
fn partition_ranges(block_size: usize, predictor_order: usize, order: u32) -> Vec<(usize, usize)> {
    let partitions = 1_usize << order;
    let partition_len = block_size >> order;
    let mut ranges = Vec::with_capacity(partitions);
    let mut start = 0_usize;
    for index in 0..partitions {
        let len = if index == 0 {
            partition_len - predictor_order
        } else {
            partition_len
        };
        ranges.push((start, start + len));
        start += len;
    }
    ranges
}

/// Evaluates one (order, method) combination, returning the per-partition
/// choices and the exact total bit cost including selectors, or `None` when
/// some partition cannot be represented (no escape width fits the 5-bit
/// header and every Rice cost overflows).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "partition sizes and the mean estimate are bounded by the block length"
)]
fn evaluate(
    residuals: &[i64],
    block_size: usize,
    predictor_order: usize,
    order: u32,
    rice2: bool,
) -> Option<(Vec<Partition>, u64)> {
    let param_bits: u64 = if rice2 { 5 } else { 4 };
    let max_param: i32 = if rice2 { 30 } else { 14 };
    // The residual coding header (2-bit method + 4-bit partition order) is
    // written once per residual block, before the first partition.
    let mut total_bits = 6_u64;
    let mut choices = Vec::new();
    for (start, end) in partition_ranges(block_size, predictor_order, order) {
        let partition = &residuals[start..end];
        // Estimated parameter from the mean zigzag magnitude.
        let mut mean = 0.0_f64;
        for &residual in partition {
            mean += zigzag(residual) as f64;
        }
        mean /= partition.len().max(1) as f64;
        let estimate: i32 = if mean >= 1.0 {
            mean.log2().floor() as i32
        } else {
            0
        };
        let mut candidates: Vec<u32> = Vec::new();
        for candidate in [estimate - 1, estimate, estimate + 1] {
            if candidate < 0 || candidate > max_param {
                continue;
            }
            let param = u32::try_from(candidate).unwrap_or(0);
            if !candidates.contains(&param) {
                candidates.push(param);
            }
        }
        let width = escape_width(partition);
        // The 5-bit escape header carries the width directly, so widths above
        // 31 cannot be emitted.
        let mut best_choice = if width <= 31 {
            Some(Partition::Escape { width })
        } else {
            None
        };
        let mut best_bits = if width <= 31 {
            param_bits + 5 + u64::from(width) * partition.len() as u64
        } else {
            u64::MAX
        };
        for param in candidates {
            let mut bits = param_bits;
            for &residual in partition {
                let mapped = zigzag(residual);
                bits = bits.checked_add((mapped >> param).checked_add(1 + u64::from(param))?)?;
            }
            if best_choice.is_none() || bits < best_bits {
                best_bits = bits;
                best_choice = Some(Partition::Param(param));
            }
        }
        let choice = best_choice?;
        total_bits = total_bits.checked_add(best_bits)?;
        choices.push(choice);
    }
    Some((choices, total_bits))
}

/// Picks the cheapest partitioned-Rice plan for `residuals` by exact bit
/// cost, or `None` when no partition order/method can represent them (the
/// caller then falls back to a verbatim subframe). Ties keep the earliest
/// candidate (order ascending, Rice before Rice2). Only partition orders
/// dividing `block_size` evenly (with a non-empty first partition) are
/// admissible, per RFC 9639.
pub(crate) fn plan(
    residuals: &[i64],
    block_size: usize,
    predictor_order: usize,
) -> Option<RicePlan> {
    if residuals.is_empty() {
        return Some(RicePlan {
            order: 0,
            rice2: false,
            partitions: Vec::new(),
            bits: 0,
        });
    }
    let mut best: Option<RicePlan> = None;
    for order in 0_u32..=7 {
        let partition_count = 1_usize << order;
        if partition_count > block_size
            || !block_size.is_multiple_of(partition_count)
            || (block_size >> order) <= predictor_order
        {
            continue;
        }
        for rice2 in [false, true] {
            let Some((partitions, bits)) =
                evaluate(residuals, block_size, predictor_order, order, rice2)
            else {
                continue;
            };
            let is_better = match &best {
                Some(current) => bits < current.bits,
                None => true,
            };
            if is_better {
                best = Some(RicePlan {
                    order,
                    rice2,
                    partitions,
                    bits,
                });
            }
        }
    }
    best
}

/// Writes `residuals` to `sink` according to `plan`.
pub(crate) fn write(
    sink: &mut ByteSink,
    residuals: &[i64],
    plan: &RicePlan,
    block_size: usize,
    predictor_order: usize,
) {
    // Residual header (RFC 9639): 2-bit coding method (`00` Rice with a
    // 4-bit parameter, `01` Rice2 with a 5-bit parameter) followed by the
    // 4-bit partition order.
    sink.write_bits(u32::from(plan.rice2), 2);
    sink.write_bits(plan.order, 4);
    let param_bits = if plan.rice2 { 5 } else { 4 };
    let escape_param = if plan.rice2 { 31 } else { 15 };
    let ranges = partition_ranges(block_size, predictor_order, plan.order);
    for (partition_index, choice) in plan.partitions.iter().enumerate() {
        let Some((start, end)) = ranges.get(partition_index).copied() else {
            continue;
        };
        let partition = &residuals[start..end];
        match choice {
            Partition::Param(param) => {
                sink.write_bits(*param, param_bits);
                for &residual in partition {
                    let mapped = zigzag(residual);
                    let quotient = mapped >> param;
                    // FLAC unary coding: the quotient as that many zero
                    // bits followed by a one bit.
                    for _ in 0..quotient {
                        sink.write_bit(false);
                    }
                    sink.write_bit(true);
                    if *param > 0 {
                        let mask = (1_u64 << param) - 1;
                        let remainder = u32::try_from(mapped & mask).unwrap_or(u32::MAX);
                        sink.write_bits(remainder, *param);
                    }
                }
            }
            Partition::Escape { width } => {
                sink.write_bits(escape_param, param_bits);
                sink.write_bits(*width, 5);
                for &residual in partition {
                    sink.write_signed(residual, *width);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::plan;

    #[test]
    fn unrepresentable_residuals_have_no_plan() {
        // Neither a 5-bit escape width nor a Rice parameter can represent
        // this residual, so the caller must fall back to a verbatim subframe
        // instead of emitting a truncated escape.
        assert!(plan(&[i64::MAX], 1, 0).is_none());
        assert!(plan(&[i64::MIN], 1, 0).is_none());
    }

    #[test]
    fn small_residuals_plan_successfully() {
        let residuals = [0_i64, 1, -1, 2, -2, 7, -8];
        let chosen = plan(&residuals, residuals.len(), 0);
        assert!(chosen.is_some());
    }
}
