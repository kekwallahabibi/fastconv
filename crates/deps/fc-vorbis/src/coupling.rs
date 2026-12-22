//! Square-polar channel coupling (Vorbis I §4.3.3).
//!
//! Coupling re-expresses a channel pair per spectral bin as a magnitude
//! channel and an angle channel. The encoder setup currently ships zero
//! coupling steps (independent channels, which is always valid), while the
//! transforms below are implemented and round-trip tested so the setup can
//! enable coupling steps without further DSP work. [`square_polar_forward`]
//! is the exact inverse of [`square_polar_inverse`] (the decoder operation).

/// Applies the decoder inverse coupling in place to a channel pair:
/// `magnitude`/`angle` residue vectors become the two channel vectors.
pub fn square_polar_inverse(magnitude: &mut [f32], angle: &mut [f32]) {
    for (m, a) in magnitude.iter_mut().zip(angle.iter_mut()) {
        let (new_m, new_a) = couple_point(*m, *a);
        *m = new_m;
        *a = new_a;
    }
}

/// Encoder coupling: re-expresses channel vectors `first`/`second` (which
/// will be stored in the magnitude/angle channels) so that
/// [`square_polar_inverse`] separates them again. Per bin this chooses the
/// quadrant of the decoder mapping that reproduces both values.
pub fn square_polar_forward(magnitude: &mut [f32], angle: &mut [f32]) {
    for (m, a) in magnitude.iter_mut().zip(angle.iter_mut()) {
        let (new_m, new_a) = couple_forward_point(*m, *a);
        *m = new_m;
        *a = new_a;
    }
}

fn couple_point(m: f32, a: f32) -> (f32, f32) {
    if m > 0.0 {
        if a > 0.0 { (m, m - a) } else { (m + a, m) }
    } else if a > 0.0 {
        (m, m + a)
    } else {
        (m - a, m)
    }
}

fn couple_forward_point(x: f32, y: f32) -> (f32, f32) {
    // Inverse mapping, by quadrant of the desired outputs (x, y):
    // - x>=0, y>=0, x>=y:  m=x, a=x-y       (m>0, a>=0 branch)
    // - x>=0, y>=0, x<y:   m=y, a=x-y       (m>0, a<0 branch)
    // - x>=0, y<0:         m=x, a=x-y       (m>0, a>0 branch, since a=x-y>0)
    // - x<0,  y>=0:        m=x, a=y-x       (m<0, a>0 branch)
    // - x<0,  y<0,  x<=y:  m=x, a=y-x       (m<0, a>=0 branch)
    // - x<0,  y<0,  x>y:   m=y, a=y-x       (m<0, a<0 branch)
    if x >= 0.0 && y >= 0.0 {
        if x >= y { (x, x - y) } else { (y, x - y) }
    } else if x > 0.0 {
        // y < 0 here; the m>0, a>0 region reproduces both signs.
        (x, x - y)
    } else if x == 0.0 {
        // y < 0 here: only the m<=0, a<=0 region reproduces the signs.
        (y, y - x)
    } else if y >= 0.0 || x <= y {
        (x, y - x)
    } else {
        (y, y - x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_is_exact_inverse_of_inverse() {
        // Deterministic pseudo-random pairs across all quadrants.
        let mut state = 0x1234_5678_u32;
        let next = |state: &mut u32| {
            *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let unit = crate::bitpack::f32_from_u32(*state >> 8) / 16_777_216.0;
            unit * 4.0 - 2.0
        };
        for _ in 0..2000 {
            let x = next(&mut state);
            let y = next(&mut state);
            let (m, a) = couple_forward_point(x, y);
            let (round_m, round_a) = couple_point(m, a);
            assert!(
                (round_m - x).abs() < 1e-6 && (round_a - y).abs() < 1e-6,
                "({x}, {y}) -> ({m}, {a}) -> ({round_m}, {round_a})"
            );
        }
        // Exact zeros and axis points.
        for &(x, y) in &[(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (0.0, -1.0), (-1.0, 0.0)] {
            let (m, a) = couple_forward_point(x, y);
            assert_eq!(couple_point(m, a), (x, y), "({x}, {y}) via ({m}, {a})");
        }
    }
}
