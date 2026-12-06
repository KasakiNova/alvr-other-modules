#version 300 es
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Copyright (C) 2026 alvr-slice-stream contributors

#extension GL_OES_EGL_image_external_essl3 : enable

precision highp float;

uniform samplerExternalOES u_tex;

// Precomputed on CPU via `alvr_slice_stream::uv_math::compute_slice_uv_params`:
// Applies `BothEyesSbs` [0.0, 0.5]/[0.5, 1.0] split and 0.5px inward stereo-seam clamp
// strictly in pre-crop logical space BEFORE remapping through `crop-rect` into padded
// AHardwareBuffer UVs (with 1.0px 4:2:0 chroma guard on macroblock-padded edges).
uniform vec2 u_uv_offset;
uniform vec2 u_uv_scale;
uniform vec2 u_uv_min;
uniform vec2 u_uv_max;

// Eye-local destination rectangle extent in staging pixels: vec2(dst_w, dst_h).
uniform vec2 u_dst_size_px;
// Full overlap intersection width O (in pixels) on [left, top, right, bottom]; 0 on outer edges.
uniform vec4 u_overlap_band_px;
// Overlap blend width F (0.0 = hard midpoint crop; 0 < F <= O = smoothstep feathering).
uniform float u_feather_px;

// Per-slice color correction matrix (identity by default; BT.601->BT.709 correction matrix if
// an Android/Adreno decoder mis-tags a <720p horizontal strip as BT.601).
uniform mat3 u_color_matrix;

// Convert from limited colors to full (matches stock ALVR staging_fragment.glsl).
const float LIMITED_MIN = 16.0 / 255.0;
const float LIMITED_MAX = 235.0 / 255.0;

in vec2 v_local_uv;
out vec4 out_color;

float edge_weight(float dist_from_edge, float overlap_band, float feather, bool inclusive_mid) {
    if (overlap_band <= 0.0) {
        return 1.0;
    }
    if (feather <= 0.0) {
        float half_ov = 0.5 * overlap_band;
        bool inside = inclusive_mid ? (dist_from_edge >= half_ov) : (dist_from_edge > half_ov);
        return inside ? 1.0 : 0.0;
    }
    float f = min(feather, overlap_band);
    float margin = 0.5 * (overlap_band - f);
    float t = clamp((dist_from_edge - margin) / f, 0.0, 1.0);
    return smoothstep(0.0, 1.0, t);
}

void main() {
    vec2 sample_uv = clamp(u_uv_offset + v_local_uv * u_uv_scale, u_uv_min, u_uv_max);
    vec3 color = texture(u_tex, sample_uv).rgb;

    color = clamp(u_color_matrix * color, 0.0, 1.0);

#ifdef FIX_LIMITED_RANGE
    color = LIMITED_MIN + ((LIMITED_MAX - LIMITED_MIN) * color);
#endif

    vec2 p = v_local_uv * u_dst_size_px;
    float w_l = edge_weight(p.x, u_overlap_band_px.x, u_feather_px, true);
    float w_t = edge_weight(p.y, u_overlap_band_px.y, u_feather_px, true);
    float w_r = edge_weight(u_dst_size_px.x - p.x, u_overlap_band_px.z, u_feather_px, false);
    float w_b = edge_weight(u_dst_size_px.y - p.y, u_overlap_band_px.w, u_feather_px, false);
    float w = (w_l * w_r) * (w_t * w_b);

    // IMPORTANT (Revision #2 — Anti-Double-Gamma Invariant):
    // Do NOT apply `srgb_to_linear()` here while ALVR's `stream.wgsl` has `ENABLE_SRGB_CORRECTION`
    // enabled. On `GL_SRGB8_ALPHA8`, GLES 3.0 hardware blends in FBO linear space (`GL_ONE, GL_ONE`)
    // and stores `linear_to_srgb(sum(color_i * w_i))`, which `stream.wgsl` (`Rgba8UnormSrgb`)
    // hardware-decodes back to exact `sum(color_i * w_i)` before SGSR and `ENABLE_SRGB_CORRECTION`.
    // On `GL_RGBA8` and `GL_RGBA16F`, hardware sums `color_i * w_i` directly.
    out_color = vec4(color * w, w);
}
