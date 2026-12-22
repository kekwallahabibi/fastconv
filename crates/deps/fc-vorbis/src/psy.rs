//! Psychoacoustic simplifications: quality/bitrate to quantizer step,
//! per-frequency step weighting, and transient detection for block-size
//! switching. This is a deliberately small model — a smooth frequency
//! weighting plus short-window energy concentration — tuned so the default
//! quality point keeps quantization noise well below the signal on smooth
//! content while transients switch to short blocks.

/// Quantizer step for a VBR quality in `[-0.2, 1.0]` (clamped).
/// Anchors: quality -0.2 -> 0.15 (smallest files), 0.4 -> ~0.017,
/// 1.0 -> 0.002. The step is in units of the floor curve amplitude.
#[must_use]
pub fn step_for_quality(quality: f32) -> f32 {
    let clamped = if quality.is_finite() {
        quality.clamp(-0.2, 1.0)
    } else {
        0.4
    };
    let t = (clamped + 0.2) / 1.2;
    // Geometric interpolation between the anchor steps.
    0.15_f32 * (0.002_f32 / 0.15_f32).powf(t)
}

/// Quantizer step for an average-bitrate target. `bits_per_sample` is the
/// total budget across all channels; the step shrinks as the budget grows,
/// which keeps encoded size monotone in the requested bitrate.
#[must_use]
pub fn step_for_bitrate(bitrate_bps: u32, sample_rate: u32, channels: u32) -> f32 {
    let samples_per_second = f64::from(sample_rate.max(1)) * f64::from(channels.max(1));
    let ratio = f64::from(bitrate_bps.max(1)) / samples_per_second;
    let step = 0.045 / ratio.powf(0.65);
    if step.is_finite() {
        crate::bitpack::f32_from_f64(step).clamp(0.002, 0.30)
    } else {
        0.03
    }
}

#[cfg(test)]
fn f32_of(value: usize) -> f32 {
    crate::bitpack::f32_from_u32(u32::try_from(value).unwrap_or(u32::MAX))
}

/// Detects a transient in a mono-mixed lookahead region: true when some
/// 128-sample window concentrates far more energy than the region's typical
/// window. Windows overlap by half so an impulse straddling a boundary still
/// lands fully inside one of them, and the comparison uses the median of the
/// other windows so two equally loud transients are not averaged away.
/// `region` holds per-channel slices (already extracted timeline samples,
/// zero-padded by the caller where needed).
#[must_use]
pub fn is_transient(region: &[&[f32]]) -> bool {
    const WINDOW: usize = 128;
    const STRIDE: usize = WINDOW / 2;
    let length = region.iter().map(|plane| plane.len()).min().unwrap_or(0);
    if length < WINDOW {
        return false;
    }
    let windows = (length - WINDOW) / STRIDE + 1;
    if windows < 2 {
        return false;
    }
    let mut energies = Vec::with_capacity(windows);
    for start in (0..).step_by(STRIDE).take(windows) {
        let end = start + WINDOW;
        let mut energy = 0.0_f64;
        for plane in region {
            if let Some(segment) = plane.get(start..end) {
                for &sample in segment {
                    let value = f64::from(sample);
                    energy += value * value;
                }
            }
        }
        energies.push(energy);
    }
    energies.sort_by(f64::total_cmp);
    let peak = energies.pop().unwrap_or(0.0);
    let typical = energies.get(energies.len() / 2).copied().unwrap_or(0.0);
    // Absolute floor guards silence; comparing against the median of the
    // other windows guards steady tones (whose window energies are nearly
    // equal even when loud) without letting one hot window raise its own
    // baseline.
    peak > 1e-6 && (typical <= 0.0 || peak > 8.0 * typical)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quality_steps_decrease_with_quality() {
        let low = step_for_quality(-0.2);
        let mid = step_for_quality(0.4);
        let high = step_for_quality(1.0);
        assert!(low > mid && mid > high, "{low} {mid} {high}");
        assert!((mid - 0.0173).abs() < 0.002, "mid step {mid}");
        // Out-of-range qualities clamp.
        assert_eq!(step_for_quality(5.0), high);
        assert_eq!(step_for_quality(-5.0), low);
    }

    #[test]
    fn bitrate_steps_decrease_with_bitrate() {
        let low = step_for_bitrate(64_000, 44_100, 2);
        let high = step_for_bitrate(192_000, 44_100, 2);
        assert!(high < low, "{low} vs {high}");
    }

    #[test]
    fn steady_tone_is_not_transient_but_click_is() {
        let tone: Vec<f32> = (0..1024).map(|i| (f32_of(i) * 0.1).sin() * 0.5).collect();
        assert!(!is_transient(&[&tone[..]]));
        let mut click = vec![0.0_f32; 1024];
        for sample in &mut click[500..508] {
            *sample = 0.9;
        }
        assert!(is_transient(&[&click[..]]));
        assert!(!is_transient(&[&[][..]]));
    }
}
