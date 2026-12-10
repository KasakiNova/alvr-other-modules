// SPDX-License-Identifier: GPL-3.0-or-later
//
// Copyright (C) 2026 alvr-slice-stream contributors

/// Half-open crop rectangle `[left, right) x [top, bottom)` in decoded buffer texels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CropRect {
    pub left: u32,
    pub top: u32,
    pub right: u32,
    pub bottom: u32,
}

impl CropRect {
    #[must_use]
    pub const fn new(left: u32, top: u32, right: u32, bottom: u32) -> Self {
        Self {
            left,
            top,
            right,
            bottom,
        }
    }

    /// Converts Android `AMediaFormat` inclusive `(left, top, right, bottom)` into half-open rect.
    #[must_use]
    pub const fn from_inclusive(left: u32, top: u32, right: u32, bottom: u32) -> Self {
        Self {
            left,
            top,
            right: right.saturating_add(1),
            bottom: bottom.saturating_add(1),
        }
    }

    #[must_use]
    pub const fn width(&self) -> u32 {
        self.right.saturating_sub(self.left)
    }

    #[must_use]
    pub const fn height(&self) -> u32 {
        self.bottom.saturating_sub(self.top)
    }

    #[must_use]
    pub const fn is_valid_within(&self, buf: BufferExtent) -> bool {
        self.right > self.left
            && self.bottom > self.top
            && self.right <= buf.width
            && self.bottom <= buf.height
    }

    /// Uses the first valid decoder crop for the origin and bounds (AImage, then MediaFormat).
    /// The encoder copies only the negotiated content into the aligned surface; never sample
    /// beyond that content even if the decoder reports the entire coded surface as visible.
    #[must_use]
    pub fn resolve_with_fallback(
        aimage_crop: Option<Self>,
        format_crop: Option<Self>,
        valid_width: u32,
        valid_height: u32,
        buf: BufferExtent,
    ) -> Self {
        let crop = aimage_crop
            .filter(|crop| crop.is_valid_within(buf))
            .or_else(|| format_crop.filter(|crop| crop.is_valid_within(buf)))
            .unwrap_or_else(|| Self::new(0, 0, buf.width.max(1), buf.height.max(1)));

        Self::new(
            crop.left,
            crop.top,
            crop.left + crop.width().min(valid_width.max(1)),
            crop.top + crop.height().min(valid_height.max(1)),
        )
    }
}

/// Backing `AHardwareBuffer` allocation dimensions in texels (often 16/32/64/128px padded).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BufferExtent {
    pub width: u32,
    pub height: u32,
}

impl BufferExtent {
    #[must_use]
    pub const fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }
}

/// Which horizontal half of the valid pre-crop slice is sampled for the target eye FBO.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EyeHalf {
    /// Dedicated single-eye slice (`SliceEyeTarget::Left` or `Right`).
    #[default]
    Full,
    /// Left eye pass of a full-width stereo strip (`SliceEyeTarget::BothEyesSbs`).
    LeftHalf,
    /// Right eye pass of a full-width stereo strip (`SliceEyeTarget::BothEyesSbs`).
    RightHalf,
}

/// Decoder-reported YCbCr color standard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorStandard {
    #[default]
    Bt709,
    Bt601,
    Bt2020,
}

/// Precomputed GPU shader uniforms for branchless `crop-rect` + stereo-seam-safe UV remapping:
/// `sample_uv = clamp(uv_offset + local_uv * uv_scale, uv_min, uv_max)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SliceUvParams {
    pub uv_offset: [f32; 2],
    pub uv_scale: [f32; 2],
    pub uv_min: [f32; 2],
    pub uv_max: [f32; 2],
}

/// Computes exact `SliceUvParams` for a decoded slice surface.
///
/// **Revision #3 Invariant (`BothEyesSbs` Stereo Seam vs `crop-rect` Order):**
/// Splitting `[0.0, 0.5]` (Left) vs `[0.5, 1.0]` (Right) and clamping `0.5px` inward from the
/// stereo seam are performed strictly in pre-crop logical space `[crop_l, crop_r)` **before**
/// normalizing by the padded `AHardwareBuffer` extent `(buf.width, buf.height)`.
///
/// **4:2:0 Chroma Padded-Edge Guard:**
/// When `crop.right < buf.width` (or `crop.bottom < buf.height`), the outer padded edge is inset
/// by `1.0px` instead of `0.5px` so half-resolution 4:2:0 chroma bilinear taps never sample
/// uninitialized decoder macroblock padding.
#[must_use]
pub fn compute_slice_uv_params(
    crop: CropRect,
    buf: BufferExtent,
    eye_half: EyeHalf,
) -> SliceUvParams {
    let buf_w = buf.width.max(1) as f32;
    let buf_h = buf.height.max(1) as f32;

    let crop_l = crop.left.min(buf.width.saturating_sub(1)) as f32;
    let crop_t = crop.top.min(buf.height.saturating_sub(1)) as f32;
    let crop_r = crop.right.clamp(crop.left.saturating_add(1), buf.width.max(1)) as f32;
    let crop_b = crop.bottom.clamp(crop.top.saturating_add(1), buf.height.max(1)) as f32;

    let crop_w = (crop_r - crop_l).max(1.0);
    let crop_h = (crop_b - crop_t).max(1.0);

    // 1.0px guard on macroblock-padded edges shields 4:2:0 half-res chroma bilinear filtering.
    let pad_right_inset = if crop.right < buf.width { 1.0 } else { 0.5 };
    let pad_bottom_inset = if crop.bottom < buf.height { 1.0 } else { 0.5 };

    let (logical_u0, logical_u_span, min_px_x, max_px_x) = match eye_half {
        EyeHalf::Full => (
            crop_l,
            crop_w,
            crop_l + 0.5,
            crop_r - pad_right_inset,
        ),
        EyeHalf::LeftHalf => {
            let half_w = 0.5 * crop_w;
            (
                crop_l,
                half_w,
                crop_l + 0.5,
                crop_l + half_w - 0.5,
            )
        }
        EyeHalf::RightHalf => {
            let half_w = 0.5 * crop_w;
            (
                crop_l + half_w,
                half_w,
                crop_l + half_w + 0.5,
                crop_r - pad_right_inset,
            )
        }
    };

    let min_px_y = crop_t + 0.5;
    let max_px_y = crop_b - pad_bottom_inset;

    // Guard tiny degenerate crops so min <= max always holds for `clamp`.
    let (clamped_min_x, clamped_max_x) = if min_px_x <= max_px_x {
        (min_px_x, max_px_x)
    } else {
        let mid = 0.5 * (min_px_x + max_px_x);
        (mid, mid)
    };
    let (clamped_min_y, clamped_max_y) = if min_px_y <= max_px_y {
        (min_px_y, max_px_y)
    } else {
        let mid = 0.5 * (min_px_y + max_px_y);
        (mid, mid)
    };

    SliceUvParams {
        uv_offset: [logical_u0 / buf_w, crop_t / buf_h],
        uv_scale: [logical_u_span / buf_w, crop_h / buf_h],
        uv_min: [clamped_min_x / buf_w, clamped_min_y / buf_h],
        uv_max: [clamped_max_x / buf_w, clamped_max_y / buf_h],
    }
}

/// Evaluates the exact UV sampled in `staging_slice_fragment.glsl`.
#[must_use]
pub fn sample_uv(local_uv: [f32; 2], params: &SliceUvParams) -> [f32; 2] {
    let u = (params.uv_offset[0] + local_uv[0] * params.uv_scale[0])
        .clamp(params.uv_min[0], params.uv_max[0]);
    let v = (params.uv_offset[1] + local_uv[1] * params.uv_scale[1])
        .clamp(params.uv_min[1], params.uv_max[1]);
    [u, v]
}

#[inline]
fn smoothstep01(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

#[inline]
fn edge_weight(dist_from_edge: f32, overlap_band: f32, feather_px: f32, inclusive_mid: bool) -> f32 {
    if overlap_band <= 0.0 {
        return 1.0;
    }
    if feather_px <= 0.0 {
        let half = 0.5 * overlap_band;
        let inside = if inclusive_mid {
            dist_from_edge >= half
        } else {
            dist_from_edge > half
        };
        return if inside { 1.0 } else { 0.0 };
    }
    let f = feather_px.min(overlap_band);
    let margin = 0.5 * (overlap_band - f);
    smoothstep01((dist_from_edge - margin) / f)
}

/// Evaluates the exact partition-of-unity overlap feather weight `w ∈ [0.0, 1.0]` for a pixel
/// `(px, py)` inside a slice's eye-local `dst_rect` of size `(dst_w, dst_h)`.
///
/// `overlap_band_px` is `[left, top, right, bottom]` **full intersection width `O`** shared with
/// neighboring slices (`0` on outer eye edges).
///
/// Because `smoothstep01(t) + smoothstep01(1 - t) == 1.0` identically, the sum of weights across
/// all slices covering any pixel (1D seam or 4-way 2D tile corner) equals `1.0` exactly.
#[must_use]
pub fn evaluate_feather_weight(
    px: f32,
    py: f32,
    dst_w: f32,
    dst_h: f32,
    overlap_band_px: [u16; 4],
    feather_px: u16,
) -> f32 {
    let f = f32::from(feather_px);
    let w_l = edge_weight(px, f32::from(overlap_band_px[0]), f, true);
    let w_t = edge_weight(py, f32::from(overlap_band_px[1]), f, true);
    let w_r = edge_weight(dst_w - px, f32::from(overlap_band_px[2]), f, false);
    let w_b = edge_weight(dst_h - py, f32::from(overlap_band_px[3]), f, false);
    (w_l * w_r) * (w_t * w_b)
}

/// Exact IEC 61966-2-1 sRGB-to-linear transfer function (matches ALVR `stream.wgsl`).
#[must_use]
pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Exact IEC 61966-2-1 linear-to-sRGB transfer function.
#[must_use]
pub fn linear_to_srgb(c: f32) -> f32 {
    let x = c.clamp(0.0, 1.0);
    if x <= 0.003_130_8 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

/// Identity 3x3 color correction matrix (row-major).
#[must_use]
pub const fn identity_color_matrix() -> [[f32; 3]; 3] {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

/// Exact 3x3 row-major RGB correction matrix (`M_bt709_yuv2rgb * M_bt601_rgb2yuv`) to recover true
/// BT.709 RGB when an Android/Adreno decoder heuristically decoded a `<720p` BT.709 strip using
/// the BT.601 YCbCr matrix. Every row sums to `1.0` (preserves neutral gray identically).
#[must_use]
pub const fn bt601_to_bt709_matrix() -> [[f32; 3]; 3] {
    [
        [1.086_4, -0.072_349_2, -0.014_050_8],
        [0.096_546_2, 0.845_051_6, 0.058_402_2],
        [-0.014_106_3, -0.027_693_7, 1.041_8],
    ]
}

/// Applies a row-major 3x3 color matrix to an RGB triplet.
#[must_use]
pub fn apply_color_matrix(m: &[[f32; 3]; 3], rgb: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * rgb[0] + m[0][1] * rgb[1] + m[0][2] * rgb[2],
        m[1][0] * rgb[0] + m[1][1] * rgb[1] + m[1][2] * rgb[2],
        m[2][0] * rgb[0] + m[2][1] * rgb[1] + m[2][2] * rgb[2],
    ]
}

/// Matches ALVR `staging_fragment.glsl`'s `FIX_LIMITED_RANGE` remap.
#[must_use]
pub fn apply_limited_range_fix(rgb: [f32; 3]) -> [f32; 3] {
    const LIMITED_MIN: f32 = 16.0 / 255.0;
    const LIMITED_MAX: f32 = 235.0 / 255.0;
    const SPAN: f32 = LIMITED_MAX - LIMITED_MIN;
    [
        LIMITED_MIN + SPAN * rgb[0],
        LIMITED_MIN + SPAN * rgb[1],
        LIMITED_MIN + SPAN * rgb[2],
    ]
}

/// Target GLES `staging_texture` FBO format used by ALVR's `StagingRenderer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StagingFboFormat {
    /// `GL_SRGB8_ALPHA8` (default SDR on Quest/Pico). Hardware blends in FBO linear space and
    /// stores `linear_to_srgb`, which `stream.wgsl` (`Rgba8UnormSrgb`) decodes back via `srgb_to_linear`.
    Srgb8Alpha8,
    /// `GL_RGBA8` (non-sRGB SDR fallback).
    Rgba8Unorm,
    /// `GL_RGBA16F` (HDR swapchain).
    Rgba16Float,
}

/// Exact CPU mirror of `staging_slice_fragment.glsl` + GLES 3.0 `GL_ONE, GL_ONE` FBO blending
/// followed by `stream.wgsl`'s `textureSample(stream_texture, ...)` readback.
///
/// Used for exhaustive Revision #2 luminance-invariance and zero-double-gamma verification.
#[must_use]
pub fn composite_weighted_slices(
    samples: &[([f32; 3], f32)],
    fbo_format: StagingFboFormat,
) -> [f32; 3] {
    match fbo_format {
        StagingFboFormat::Srgb8Alpha8 => {
            // Simulate sequential GLES 3.0 GL_SRGB8_ALPHA8 FBO additive draws (`GL_ONE, GL_ONE`):
            // FBO starts cleared to 0; each draw decodes dst sRGB->linear, adds src (c * w),
            // clamps to [0, 1], encodes linear->sRGB, and quantizes to 8-bit UNORM.
            let mut stored_u8 = [0u8; 3];
            for &(rgb, w) in samples {
                for ch in 0..3 {
                    let dst_lin = srgb_to_linear(f32::from(stored_u8[ch]) / 255.0);
                    let sum = (dst_lin + rgb[ch] * w).clamp(0.0, 1.0);
                    let encoded = (linear_to_srgb(sum) * 255.0).round().clamp(0.0, 255.0) as u8;
                    stored_u8[ch] = encoded;
                }
            }
            // `stream.wgsl` samples `Rgba8UnormSrgb`, applying hardware `srgb_to_linear`.
            [
                srgb_to_linear(f32::from(stored_u8[0]) / 255.0),
                srgb_to_linear(f32::from(stored_u8[1]) / 255.0),
                srgb_to_linear(f32::from(stored_u8[2]) / 255.0),
            ]
        }
        StagingFboFormat::Rgba8Unorm => {
            let mut stored_u8 = [0u8; 3];
            for &(rgb, w) in samples {
                for ch in 0..3 {
                    let dst = f32::from(stored_u8[ch]) / 255.0;
                    let sum = (dst + rgb[ch] * w).clamp(0.0, 1.0);
                    stored_u8[ch] = (sum * 255.0).round().clamp(0.0, 255.0) as u8;
                }
            }
            [
                f32::from(stored_u8[0]) / 255.0,
                f32::from(stored_u8[1]) / 255.0,
                f32::from(stored_u8[2]) / 255.0,
            ]
        }
        StagingFboFormat::Rgba16Float => {
            let mut acc = [0.0f32; 3];
            for &(rgb, w) in samples {
                acc[0] += rgb[0] * w;
                acc[1] += rgb[1] * w;
                acc[2] += rgb[2] * w;
            }
            acc
        }
    }
}
