// SPDX-License-Identifier: GPL-3.0-or-later
//
// Adapted from WiVRn server/compositor/foveation.cpp and server/compositor/shaders/foveation.comp.
// Copyright (C) 2024 galister <galister@librevr.org>
// Copyright (C) 2025, 2026 Patrick Nicolas <patricknicolas@laposte.net>
//
// Encoding maps an encoded coordinate u in [0,1] to a source coordinate with
//   b = atan(a * (1 - c) / lambda) - a
//   source = lambda / a * tan(a * (2*u - 1) + b) + c
// Decoding needs the analytic inverse; uv below is the source UV in [0,1]:
//   s = 2*uv - 1
//   u = 0.5 * ((atan((s - c) * a / lambda) - b) / a + 1)
// scale is lambda (actual encoded/source size), curvature is a, offset is b
// (precomputed by the caller), and center is c. The caller mirrors c for the
// right eye. a == 0 maps to identity; endpoints are clamped to [0,1].

fn nonlinear_foveation_uv(
    uv: vec2f,
    scale: vec2f,
    curvature: vec2f,
    offset: vec2f,
    center: vec2f,
) -> vec2f {
    let nonzero = curvature != vec2f(0.0);
    let safe_curvature = select(vec2f(1.0), curvature, nonzero);
    let source = 2.0 * uv - 1.0;
    let mapped = 0.5
        * ((atan((source - center) * safe_curvature / scale) - offset) / safe_curvature + 1.0);
    return select(uv, clamp(mapped, vec2f(0.0), vec2f(1.0)), nonzero);
}

// Local source pixel footprint per encoded pixel, per axis:
//   1 + ((2*u - 1 - c) * a / lambda)^2
// Returns (1,1) for identity curvature. Used to widen the SGSR source kernel.
fn nonlinear_foveation_step(
    uv: vec2f,
    curvature: vec2f,
    scale: vec2f,
    center: vec2f,
) -> vec2f {
    let t = (2.0 * uv - 1.0 - center) * curvature / scale;
    return vec2f(1.0, 1.0) + t * t;
}
