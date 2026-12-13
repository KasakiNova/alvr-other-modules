#version 300 es
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Copyright (C) 2026 alvr-slice-stream contributors

#extension GL_OES_EGL_image_external_essl3 : enable

precision highp float;

#if defined(STAGING_HDR) || defined(STAGING_SDR10)
#define STAGING_PRECISION highp
#else
#define STAGING_PRECISION mediump
#endif

uniform highp samplerExternalOES u_tex;

// Precomputed on CPU via `alvr_slice_stream::uv_math::compute_slice_uv_params`:
// Applies `BothEyesSbs` [0.0, 0.5]/[0.5, 1.0] split and 0.5px inward stereo-seam clamp
// strictly in pre-crop logical space BEFORE remapping through `crop-rect` into padded
// AHardwareBuffer UVs (with 1.0px 4:2:0 chroma guard on macroblock-padded edges).
uniform vec2 u_uv_offset;
uniform vec2 u_uv_scale;
uniform vec2 u_uv_min;
uniform vec2 u_uv_max;

// Eye-local destination rectangle extent in staging pixels: vec2(dst_w, dst_h).
uniform highp vec2 u_dst_size_px;
// Full overlap intersection width O (in pixels) on [left, top, right, bottom]; 0 on outer edges.
uniform STAGING_PRECISION vec4 u_overlap_band_px;
// Overlap blend width F (0.0 = hard midpoint crop; 0 < F <= O = smoothstep feathering).
uniform STAGING_PRECISION float u_feather_px;

// BT.601->BT.709 correction for mis-tagged SDR strips; skipped otherwise.
uniform STAGING_PRECISION mat3 u_color_matrix;
// Matrix on/off, range (0 = untouched, 1 = legacy fallback, 2 = limited to full,
// 3 = restore OES headroom), overlap on/off.
uniform mediump ivec3 u_staging_modes;

#ifdef STAGING_SDR10
// Quest 2 OMX HEVC SDR expands full-range samples as 10-bit studio swing (64–940).
const highp float LIMITED_MIN = 64.0 / 1023.0;
const highp float LIMITED_MAX = 940.0 / 1023.0;
#else
const STAGING_PRECISION float LIMITED_MIN = 16.0 / 255.0;
const STAGING_PRECISION float LIMITED_MAX = 235.0 / 255.0;
#endif

in highp vec2 v_local_uv;
out STAGING_PRECISION vec4 out_color;

STAGING_PRECISION float edge_weight(
    highp float dist_from_edge, STAGING_PRECISION float overlap_band,
    STAGING_PRECISION float feather, bool inclusive_mid
) {
    if (overlap_band <= 0.0) {
        return 1.0;
    }
    if (feather <= 0.0) {
        STAGING_PRECISION float half_ov = 0.5 * overlap_band;
        bool inside = inclusive_mid ? (dist_from_edge >= half_ov) : (dist_from_edge > half_ov);
        return inside ? 1.0 : 0.0;
    }
    STAGING_PRECISION float f = min(feather, overlap_band);
    STAGING_PRECISION float margin = 0.5 * (overlap_band - f);
    // Near the far edge, subtract in highp before narrowing the distance.
    STAGING_PRECISION float distance = dist_from_edge - margin;
    STAGING_PRECISION float t = clamp(distance / f, 0.0, 1.0);
    return smoothstep(0.0, 1.0, t);
}

void main() {
    highp vec2 sample_uv = clamp(u_uv_offset + v_local_uv * u_uv_scale, u_uv_min, u_uv_max);
    STAGING_PRECISION vec3 color = texture(u_tex, sample_uv).rgb;
    if (u_staging_modes.x != 0) {
        color = u_color_matrix * color;
        if (u_staging_modes.y != 3) {
            color = clamp(color, 0.0, 1.0);
        }
    }
    if ((u_staging_modes.y & 1) != 0) {
        // Undo implicit OES expansion before the FBO can clip its headroom.
        color = LIMITED_MIN + ((LIMITED_MAX - LIMITED_MIN) * color);
    } else if (u_staging_modes.y == 2) {
        color = clamp((color - LIMITED_MIN) / (LIMITED_MAX - LIMITED_MIN), 0.0, 1.0);
    }
    #ifdef STAGING_HDR
        color = clamp(color, 0.0, 1.0);
    #endif

    STAGING_PRECISION float w = 1.0;
    if (u_staging_modes.z != 0) {
        highp vec2 p = v_local_uv * u_dst_size_px;
        highp vec4 dist = vec4(p, u_dst_size_px - p);
        // Only pixels in the narrow edge bands need the feather ramp.
        if (any(lessThan(dist, u_overlap_band_px))) {
            STAGING_PRECISION float w_l = edge_weight(dist.x, u_overlap_band_px.x, u_feather_px, true);
            STAGING_PRECISION float w_t = edge_weight(dist.y, u_overlap_band_px.y, u_feather_px, true);
            STAGING_PRECISION float w_r = edge_weight(dist.z, u_overlap_band_px.z, u_feather_px, false);
            STAGING_PRECISION float w_b = edge_weight(dist.w, u_overlap_band_px.w, u_feather_px, false);
            w = (w_l * w_r) * (w_t * w_b);
        }
    }

    // IMPORTANT (Revision #2 — Anti-Double-Gamma Invariant):
    // Do NOT apply `srgb_to_linear()` here while ALVR's `stream.wgsl` has `ENABLE_SRGB_CORRECTION`
    // enabled. On `GL_SRGB8_ALPHA8`, GLES 3.0 hardware blends in FBO linear space (`GL_ONE, GL_ONE`)
    // and stores `linear_to_srgb(sum(color_i * w_i))`, which `stream.wgsl` (`Rgba8UnormSrgb`)
    // hardware-decodes back to exact `sum(color_i * w_i)` before SGSR and `ENABLE_SRGB_CORRECTION`.
    // On `GL_RGBA8`, `GL_RGBA16F` and `GL_RGB10_A2`, hardware sums `color_i * w_i`
    // directly. GL_ONE/GL_ONE uses neither the source nor the 2-bit destination alpha.
    out_color = vec4(color * w, w);
}
