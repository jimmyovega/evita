//! sRGB <-> linear transfer functions (IEC 61966-2-1).

/// Convert one sRGB-encoded channel in `[0, 1]` to linear light.
#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.040_45 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Convert one linear-light channel in `[0, 1]` to sRGB encoding.
#[inline]
pub fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn endpoints_are_fixed() {
        assert_eq!(srgb_to_linear(0.0), 0.0);
        assert!((srgb_to_linear(1.0) - 1.0).abs() < 1e-6);
        assert!((linear_to_srgb(1.0) - 1.0).abs() < 1e-6);
    }

    proptest! {
        #[test]
        fn round_trip(c in 0.0f32..=1.0) {
            let back = linear_to_srgb(srgb_to_linear(c));
            prop_assert!((back - c).abs() < 1e-5, "{c} -> {back}");
        }

        #[test]
        fn monotonic(a in 0.0f32..=1.0, b in 0.0f32..=1.0) {
            if a < b {
                prop_assert!(srgb_to_linear(a) <= srgb_to_linear(b));
            }
        }
    }
}
