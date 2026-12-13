// SPDX-License-Identifier: GPL-3.0-or-later
//
// Adapted from WiVRn:
//   server/compositor/foveation.cpp
//   Copyright (C) 2024  galister <galister@librevr.org>
//   Copyright (C) 2025  Patrick Nicolas <patricknicolas@laposte.net>
//   server/compositor/shaders/foveation.comp
//   Copyright (C) 2026  Patrick Nicolas <patricknicolas@laposte.net>
//
// This program is free software: you can redistribute it and/or modify it under
// the terms of the GNU General Public License as published by the Free Software
// Foundation, either version 3 of the License, or (at your option) any later
// version. This program is distributed WITHOUT ANY WARRANTY; without even the
// implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
//
// Per-axis encoding map (u is the encoded coordinate in [0,1]):
//   x = 2*u - 1
//   b = atan(a * (1 - c) / lambda) - a
//   source = lambda / a * tan(a * x + b) + c
//   sourceUV = (source + 1) / 2
// a is curvature (0 = identity), c is the center in [-1,1], and lambda is the
// actual encoded/source size ratio per axis. The source footprint of this map,
// in source texels per encoded pixel, is sec^2(a*x+b) = 1 + tan^2(a*x+b); it is
// used to widen the sampling kernel toward the periphery.

#include "Sdr10Transfer.hlsli"

cbuffer FoveationVars {
    // First 64 bytes match FoveatedRendering.hlsli / FFR.cpp FoveationVars.
    uint2 targetResolution;      // source resolution, per eye
    uint2 optimizedResolution;   // encoded resolution, per eye
    float2 eyeSizeRatio;         // lambda (actual encoded/source), nonlinear mode
    float2 centerSize;
    float2 centerShiftLeft;      // c, mirrored for the right eye
    float2 centerShiftRight;     // c, mirrored for the right eye
    float2 edgeRatio;
    uint packSdr10;              // reused padding, offset 56
    float _padding;

    float2 curvatureLeft;        // a, offset 64
    float2 curvatureRight;       // a, offset 72
};

Texture2D<float4> compositionTexture;

SamplerState trilinearSampler {
    Filter = MIN_MAG_MIP_LINEAR;
};

float2 TextureToEyeUV(float2 textureUV, bool isRightEye) {
    // flip distortion horizontally for right eye
    // left: x * 2; right: (1 - x) * 2
    return float2((textureUV.x + float(isRightEye) * (1. - 2. * textureUV.x)) * 2., textureUV.y);
}

float2 EyeToTextureUV(float2 eyeUV, bool isRightEye) {
    // left: x / 2; right: 1 - x / 2
    return float2(eyeUV.x * .5 + float(isRightEye) * (1. - eyeUV.x), eyeUV.y);
}

// Defoveates one axis. sourceUV is in this eye's mirrored [0,1] space; footprint
// is the local source texel span per encoded pixel, capped at 8 so the 4x4 tap
// grid below stays close to contiguous. a == 0 is the identity mapping.
float DefoveateAxis(float u, float a, float c, float lambda, out float footprint) {
    if (abs(a) < 1e-6) {
        footprint = 1.;
        return u;
    }

    float b = atan(a * (1. - c) / lambda) - a;
    float t = tan(a * (2. * u - 1.) + b);
    float source = lambda / a * t + c;
    footprint = min(1. + t * t, 8.);
    return saturate((source + 1.) * .5);
}

float4 SampleEyeUV(float2 eyeUV, bool isRightEye, float2 halfTexel) {
    // Stay half a source texel inside this eye's half of the SBS texture so a
    // bilinear tap never reads across the stereo seam or wraps the edge.
    // Explicit base level: the kernel already prefilters, and SampleLevel keeps
    // the tap loop free of implicit-gradient instructions.
    return compositionTexture.SampleLevel(
        trilinearSampler,
        EyeToTextureUV(clamp(eyeUV, halfTexel, 1. - halfTexel), isRightEye),
        0.
    );
}

// Area-ish box filter over the local source footprint. 1 tap at the fovea,
// 2x2 in the transition band, 4x4 at most in the periphery (16 samples).
float4 SampleFootprint(float2 eyeUV, float2 footprint, bool isRightEye, float2 texel) {
    float2 halfTexel = .5 * texel; // eye-UV distance of half a source texel
    float2 spread = footprint * texel;
    int taps = max(footprint.x, footprint.y) > 3.5 ? 4 : (max(footprint.x, footprint.y) > 1.5 ? 2 : 1);

    float4 color = 0.;
    if (taps == 1) {
        color = SampleEyeUV(eyeUV, isRightEye, halfTexel);
    } else if (taps == 2) {
        for (int j = 0; j < 2; ++j) {
            for (int i = 0; i < 2; ++i) {
                float2 offset = (float2(i, j) + .5) * .5 - .5;
                color += SampleEyeUV(eyeUV + offset * spread, isRightEye, halfTexel);
            }
        }
        color *= .25;
    } else {
        for (int j = 0; j < 4; ++j) {
            for (int i = 0; i < 4; ++i) {
                float2 offset = (float2(i, j) + .5) * .25 - .5;
                color += SampleEyeUV(eyeUV + offset * spread, isRightEye, halfTexel);
            }
        }
        color *= .0625;
    }
    return color;
}

float4 main(float2 uv : TEXCOORD0) : SV_Target {
    bool isRightEye = uv.x > 0.5;
    // The encoded image extent is used as a whole, so no eyeSizeRatio divisor.
    float2 u = TextureToEyeUV(uv, isRightEye);

    float2 targetSize = max(float2(targetResolution), 1.);
    // Nonlinear sessions negotiate eyeSizeRatio as the actual encoded/source
    // lambda; optimizedResolution keeps its 64-byte-prefix slot.
    float2 lambda = max(eyeSizeRatio, 1e-6);
    float2 a = isRightEye ? curvatureRight : curvatureLeft;
    float2 c = isRightEye ? centerShiftRight : centerShiftLeft;

    float sourceX, sourceY, footprintX, footprintY;
    sourceX = DefoveateAxis(u.x, a.x, c.x, max(lambda.x, 1e-6), footprintX);
    sourceY = DefoveateAxis(u.y, a.y, c.y, max(lambda.y, 1e-6), footprintY);
    float2 sourceUV = float2(sourceX, sourceY);
    float2 footprint = float2(footprintX, footprintY);

    float4 color = SampleFootprint(sourceUV, footprint, isRightEye, 1. / targetSize);
    return packSdr10 ? PackSdr10(color.rgb) : color;
}
