#version 300 es
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Copyright (C) 2026 alvr-slice-stream contributors

// Normalized eye-local destination rectangle: [dst_x / eye_w, dst_y / eye_h, dst_w / eye_w, dst_h / eye_h].
uniform vec4 u_dst_rect_norm;

out vec2 v_local_uv;

void main() {
    vec2 quad_uv = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
    vec2 eye_uv = u_dst_rect_norm.xy + quad_uv * u_dst_rect_norm.zw;
    gl_Position = vec4((eye_uv - 0.5) * 2.0, 0.0, 1.0);
    v_local_uv = quad_uv;
}
