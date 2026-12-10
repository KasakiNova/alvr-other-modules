// SPDX-License-Identifier: GPL-3.0-or-later
//
// Adapted from WiVRn (server/compositor/foveation.cpp) for ALVR.
// Copyright (C) 2024 galister <galister@librevr.org>
// Copyright (C) 2025 Patrick Nicolas <patricknicolas@laposte.net>
// Copyright (C) 2026 alvr-slice-stream contributors

use std::f64::consts::FRAC_PI_2;

/// Rounds an axis to codec alignment without exceeding the source extent.
pub fn encoded_extent(source: u32, scale: f32) -> u32 {
    let scale = scale.clamp(0.25, 1.0);
    ((source as f32 * scale / 32.0).round() as u32 * 32).clamp(source.min(32), source)
}

/// Solves the tangent map with fixed image boundaries and 1:1 sampling at the gaze center.
/// A zero curvature represents an uncompressed axis.
pub fn curvature(scale: f32, center: f32) -> f32 {
    if !(0.0 < scale && scale < 1.0) {
        return 0.0;
    }
    let scale = f64::from(scale);
    let center = f64::from(center.clamp(-1.0, 1.0));
    let mut lower = 0.0;
    let mut upper = FRAC_PI_2;
    for _ in 0..26 {
        let a = (lower + upper) * 0.5;
        if (a * (1.0 - center) / scale).atan() + (a * (1.0 + center) / scale).atan() > 2.0 * a {
            lower = a;
        } else {
            upper = a;
        }
    }
    ((lower + upper) * 0.5) as f32
}

/// Computes the tangent map coefficients for the client's inverse shader.
pub fn coefficients(scale: f32, center: f32) -> (f32, f32) {
    let a = curvature(scale, center);
    let b = if a == 0.0 {
        0.0
    } else {
        (a * (1.0 - center.clamp(-1.0, 1.0)) / scale).atan() - a
    };
    (a, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_boundaries_and_recovers_coordinates() {
        for scale in [0.25, 0.6, 0.99, 1.0] {
            for center in [-1.0, -0.4, 0.0, 0.8, 1.0] {
                let (a, b) = coefficients(scale, center);
                if scale == 1.0 {
                    assert_eq!((a, b), (0.0, 0.0));
                    continue;
                }
                let source = |u: f32| scale / a * (a * u + b).tan() + center;
                assert!((source(-1.0) + 1.0).abs() < 1e-5);
                assert!((source(1.0) - 1.0).abs() < 1e-5);
                let mut previous = source(-1.0);
                for u in [-0.75, -0.25, 0.0, 0.25, 0.75] {
                    let x = source(u);
                    assert!(x > previous);
                    let recovered = (((x - center) * a / scale).atan() - b) / a;
                    assert!((recovered - u).abs() < 1e-5);
                    previous = x;
                }
                let at_center = -b / a;
                let slope = (source(at_center + 0.001) - source(at_center - 0.001)) / 0.002;
                assert!((slope / scale - 1.0).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn encoder_extent_stays_aligned_within_source() {
        assert_eq!(encoded_extent(1920, 0.6), 1152);
        assert_eq!(encoded_extent(1920, 0.0), 480);
        assert_eq!(encoded_extent(1920, 1.1), 1920);
        assert_eq!(encoded_extent(32, 0.25), 32);
    }
}
