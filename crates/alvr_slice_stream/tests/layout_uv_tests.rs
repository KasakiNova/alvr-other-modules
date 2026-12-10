// SPDX-License-Identifier: GPL-3.0-or-later
//
// Copyright (C) 2026 alvr-slice-stream contributors

use alvr_slice_stream::{
    BufferExtent, CropRect, EyeHalf, SliceEyeTarget, SlicePlanError, SlicePlanRequest,
    SlicePlanner, StagingFboFormat, align_up, bt601_to_bt709_matrix, composite_weighted_slices,
    compute_slice_uv_params, evaluate_feather_weight, linear_to_srgb, sample_uv,
    uv_math::{apply_color_matrix, apply_limited_range_fix, identity_color_matrix},
};

fn assert_layout_invariants(req: &SlicePlanRequest) {
    let slices = SlicePlanner::plan(req).expect("valid layout plan");
    assert!(!slices.is_empty());

    let eye_split_x = (req.frame_width / 2) & !1;
    let mut weight_sum = 0.0f64;

    for (idx, s) in slices.iter().enumerate() {
        assert_eq!(s.slice_id as usize, idx);
        // Even chroma origins.
        assert_eq!(s.frame_rect.x % 2, 0, "odd x origin on slice {idx}");
        assert_eq!(s.frame_rect.y % 2, 0, "odd y origin on slice {idx}");
        // In-bounds.
        assert!(s.frame_rect.right() <= req.frame_width);
        assert!(s.frame_rect.bottom() <= req.frame_height);
        assert!(s.frame_rect.width > 0 && s.frame_rect.height > 0);
        // Alignment.
        assert_eq!(s.encoded_width % req.align_px, 0);
        assert_eq!(s.encoded_height % req.align_px, 0);
        assert_eq!(s.encoded_width, align_up(s.frame_rect.width, req.align_px));
        assert_eq!(
            s.encoded_height,
            align_up(s.frame_rect.height, req.align_px)
        );
        // Outer bounds have zero overlap.
        if s.frame_rect.x == 0 {
            assert_eq!(s.overlap_band_px[0], 0);
        }
        if s.frame_rect.y == 0 {
            assert_eq!(s.overlap_band_px[1], 0);
        }
        if s.frame_rect.right() == req.frame_width {
            assert_eq!(s.overlap_band_px[2], 0);
        }
        if s.frame_rect.bottom() == req.frame_height {
            assert_eq!(s.overlap_band_px[3], 0);
        }
        // Stereo seam isolation for per-eye targets.
        match s.eye_target {
            SliceEyeTarget::Left => {
                assert!(s.frame_rect.right() <= eye_split_x);
                if s.frame_rect.right() == eye_split_x {
                    assert_eq!(s.overlap_band_px[2], 0);
                }
            }
            SliceEyeTarget::Right => {
                assert!(s.frame_rect.x >= eye_split_x);
                if s.frame_rect.x == eye_split_x {
                    assert_eq!(s.overlap_band_px[0], 0);
                }
            }
            SliceEyeTarget::BothEyesSbs => {
                assert_eq!(s.frame_rect.x, 0);
                assert_eq!(s.frame_rect.width, req.frame_width);
            }
        }
        weight_sum += f64::from(s.base_bitrate_weight);
    }

    assert!((weight_sum - 1.0).abs() < 1e-5, "weight_sum={weight_sum}");

    // Verify 100% full-frame pixel coverage (sampling grid for huge resolutions, exact for small).
    let step_x = (req.frame_width / 256).max(1);
    let step_y = (req.frame_height / 256).max(1);
    for y in (0..req.frame_height).step_by(step_y as usize).chain(std::iter::once(req.frame_height - 1)) {
        for x in (0..req.frame_width).step_by(step_x as usize).chain(std::iter::once(req.frame_width - 1)) {
            let covered = slices.iter().any(|s| {
                x >= s.frame_rect.x
                    && x < s.frame_rect.right()
                    && y >= s.frame_rect.y
                    && y < s.frame_rect.bottom()
            });
            assert!(covered, "uncovered pixel ({x}, {y}) for {req:?}");
        }
    }
}

#[test]
fn alignment_coverage_and_invariants_across_hmd_and_odd_prime_resolutions() {
    let resolutions = [
        (3664u32, 1920u32), // Quest 2 SBS (1832x1920 per eye)
        (4128, 2208),       // Quest 3 SBS (2064x2208 per eye)
        (4320, 2160),       // Pico 4 SBS (2160x2160 per eye)
        (1919, 1079),       // Odd prime
        (2051, 2053),       // Odd prime
        (3665, 1921),       // Odd prime near Quest 2
    ];

    for (w, h) in resolutions {
        for align in [16u32, 32, 64] {
            assert_layout_invariants(&SlicePlanRequest::eye_split_2(w, h, align));
            assert_layout_invariants(&SlicePlanRequest::full_frame_horizontal_strips(
                w, h, 2, align, 16,
            ));
            assert_layout_invariants(&SlicePlanRequest::per_eye_horizontal_strips(
                w, h, 2, align, 16,
            ));
            assert_layout_invariants(&SlicePlanRequest::per_eye_tile_grid(w, h, 2, 2, align, 16));
        }
    }

    // Hardware bounds & invalid parameter rejection.
    let mut too_big = SlicePlanRequest::eye_split_2(4128, 2208, 32);
    too_big.max_encoded_width = 1024;
    assert!(matches!(
        SlicePlanner::plan(&too_big),
        Err(SlicePlanError::ExceedsHardwareMax { .. })
    ));

    let bad_align = SlicePlanRequest::eye_split_2(4128, 2208, 15);
    assert_eq!(
        SlicePlanner::plan(&bad_align),
        Err(SlicePlanError::InvalidAlignment { align_px: 15 })
    );
}

#[test]
fn symmetric_pairwise_overlap_bands_and_exhaustive_partition_of_unity_feather() {
    // Use compact resolutions so we can exhaustively check EVERY SINGLE integer pixel
    // (including 4-way tile corners in PerEyeTileGrid(2, 2)) across feather_px in {0, 12, 16}.
    let cases = [
        SlicePlanRequest::full_frame_horizontal_strips(320, 180, 2, 16, 16),
        SlicePlanRequest::full_frame_horizontal_strips(322, 183, 4, 16, 16),
        SlicePlanRequest::per_eye_horizontal_strips(320, 180, 2, 16, 16),
        SlicePlanRequest::per_eye_tile_grid(320, 180, 2, 2, 16, 16),
        SlicePlanRequest::per_eye_tile_grid(323, 181, 2, 2, 32, 16),
    ];

    for req in &cases {
        let slices = SlicePlanner::plan(req).unwrap();

        // Pairwise symmetry check for every pair of slices within the same eye target.
        for a in &slices {
            for b in &slices {
                if a.slice_id == b.slice_id || a.eye_target != b.eye_target {
                    continue;
                }
                // Horizontal neighbors (same vertical span, A left of B).
                if a.frame_rect.y == b.frame_rect.y
                    && a.frame_rect.height == b.frame_rect.height
                    && a.frame_rect.x < b.frame_rect.x
                    && a.frame_rect.right() >= b.frame_rect.x
                {
                    let inter = a.frame_rect.right() - b.frame_rect.x;
                    assert_eq!(u32::from(a.overlap_band_px[2]), inter);
                    assert_eq!(u32::from(b.overlap_band_px[0]), inter);
                }
                // Vertical neighbors (same horizontal span, A above B).
                if a.frame_rect.x == b.frame_rect.x
                    && a.frame_rect.width == b.frame_rect.width
                    && a.frame_rect.y < b.frame_rect.y
                    && a.frame_rect.bottom() >= b.frame_rect.y
                {
                    let inter = a.frame_rect.bottom() - b.frame_rect.y;
                    assert_eq!(u32::from(a.overlap_band_px[3]), inter);
                    assert_eq!(u32::from(b.overlap_band_px[1]), inter);
                }
            }
        }

        // Exhaustive pixel-center check across every single integer pixel `(x + 0.5, y + 0.5)`.
        for feather_px in [0u16, 12, 16] {
            for y in 0..req.frame_height {
                for x in 0..req.frame_width {
                    let px_world = x as f32 + 0.5;
                    let py_world = y as f32 + 0.5;
                    let mut sum_w = 0.0f32;
                    let mut covering = 0usize;

                    for s in &slices {
                        let r = s.frame_rect;
                        if x >= r.x && x < r.right() && y >= r.y && y < r.bottom() {
                            covering += 1;
                            let local_x = px_world - r.x as f32;
                            let local_y = py_world - r.y as f32;
                            let w = evaluate_feather_weight(
                                local_x,
                                local_y,
                                r.width as f32,
                                r.height as f32,
                                s.overlap_band_px,
                                feather_px,
                            );
                            assert!((0.0..=1.0).contains(&w));
                            sum_w += w;
                        }
                    }
                    assert!(covering >= 1);
                    assert!(
                        (sum_w - 1.0).abs() < 1e-5,
                        "partition-of-unity failed at ({x},{y}) feather={feather_px} mode={:?}: sum_w={sum_w}",
                        req.mode
                    );
                }
            }
        }
    }
}

#[test]
fn revision2_srgb_linear_blending_luminance_invariance_and_no_double_gamma() {
    // Test uniform grays across the full feather ramp [0..16] on all 3 StagingFboFormats.
    // On GL_SRGB8_ALPHA8, hardware blends in FBO linear space and stream.wgsl decodes back via
    // srgb_to_linear; uniform matching pixels MUST reproduce V within 8-bit quantization (<= 1/255),
    // proving zero double-gamma darkening (which would crush 0.5 down to ~0.037).
    let test_values = [0.0f32, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0];

    for fbo in [
        StagingFboFormat::Srgb8Alpha8,
        StagingFboFormat::Rgba8Unorm,
        StagingFboFormat::Rgba16Float,
    ] {
        // On Srgb8Alpha8, 1 LSB of 8-bit sRGB encoding spans up to ~0.0088 in FBO linear space
        // near white (`1.0 - srgb_to_linear(254/255) ≈ 0.00877`), while encoded sRGB error stays
        // strictly <= 1 code value (`1/255`).
        let max_tol = match fbo {
            StagingFboFormat::Srgb8Alpha8 => 0.009,
            StagingFboFormat::Rgba8Unorm => 1.0 / 255.0 + 1e-4,
            StagingFboFormat::Rgba16Float => 1e-5,
        };

        for &v in &test_values {
            let rgb = [v, v, v];
            for px_step in 0..=16u32 {
                let px = px_step as f32 + 0.5;
                // Two overlapping slices with overlap_band = 16, feather = 12.
                let w_a = evaluate_feather_weight(100.0 - (16.0 - px), 50.0, 100.0, 100.0, [0, 0, 16, 0], 12);
                let w_b = evaluate_feather_weight(px, 50.0, 100.0, 100.0, [16, 0, 0, 0], 12);
                assert!((w_a + w_b - 1.0).abs() < 1e-5);

                let out = composite_weighted_slices(&[(rgb, w_a), (rgb, w_b)], fbo);
                for &ch_val in &out {
                    assert!(
                        (ch_val - v).abs() <= max_tol,
                        "seam luminance step on {fbo:?} for v={v} w_a={w_a} w_b={w_b}: got {ch_val}"
                    );
                    if fbo == StagingFboFormat::Srgb8Alpha8 {
                        let srgb_err_lsb =
                            (linear_to_srgb(ch_val) - linear_to_srgb(v)).abs() * 255.0;
                        assert!(
                            srgb_err_lsb <= 1.05,
                            "sRGB8 quantization exceeded 1 LSB for v={v}: err={srgb_err_lsb}"
                        );
                    }
                }
            }
        }

        // Smooth gradient across seam: monotonic with zero discontinuity.
        let mut prev = -1.0f32;
        for step in 0..16u32 {
            let px = step as f32 + 0.5;
            let grad = 0.2 + 0.6 * (px / 16.0);
            let w_a = evaluate_feather_weight(84.0 + px, 50.0, 100.0, 100.0, [0, 0, 16, 0], 12);
            let w_b = evaluate_feather_weight(px, 50.0, 100.0, 100.0, [16, 0, 0, 0], 12);
            let out = composite_weighted_slices(&[([grad; 3], w_a), ([grad; 3], w_b)], fbo);
            assert!(out[0] >= prev - 1e-4, "non-monotonic gradient on {fbo:?}");
            assert!((out[0] - grad).abs() <= max_tol);
            prev = out[0];
        }
    }

    // BT.601 -> BT.709 matrix preserves neutral gray identically (every row sums to 1.0).
    let m = bt601_to_bt709_matrix();
    let gray = apply_color_matrix(&m, [0.5, 0.5, 0.5]);
    for &ch_val in &gray {
        assert!((ch_val - 0.5).abs() < 1e-5);
    }
    let id = apply_color_matrix(&identity_color_matrix(), [0.2, 0.4, 0.8]);
    assert_eq!(id, [0.2, 0.4, 0.8]);

    let lim = apply_limited_range_fix([0.0, 0.5, 1.0]);
    assert!((lim[0] - 16.0 / 255.0).abs() < 1e-6);
    assert!((lim[2] - 235.0 / 255.0).abs() < 1e-6);
}

#[test]
fn revision3_both_eyes_sbs_pre_crop_stereo_seam_with_right_side_padding() {
    // Case A: Quest 2 full-width horizontal strip 3664x968 padded to 3680x992 (16px right padding).
    let crop_a = CropRect::new(0, 0, 3664, 968);
    let buf_a = BufferExtent::new(3680, 992);
    let left_a = compute_slice_uv_params(crop_a, buf_a, EyeHalf::LeftHalf);
    let right_a = compute_slice_uv_params(crop_a, buf_a, EyeHalf::RightHalf);

    // Stereo seam MUST sit at logical pre-crop midpoint 1832.0 (NOT padded midpoint 1840.0!).
    let left_edge_px = sample_uv([1.0, 0.5], &left_a)[0] * buf_a.width as f32;
    let right_edge_px = sample_uv([0.0, 0.5], &right_a)[0] * buf_a.width as f32;
    let right_outer_px = sample_uv([1.0, 0.5], &right_a)[0] * buf_a.width as f32;
    let bottom_px = sample_uv([0.5, 1.0], &left_a)[1] * buf_a.height as f32;

    assert!((left_edge_px - 1831.5).abs() < 1e-3, "left_edge_px={left_edge_px}");
    assert!((right_edge_px - 1832.5).abs() < 1e-3, "right_edge_px={right_edge_px}");
    // 1.0px 4:2:0 chroma guard on padded right/bottom edges.
    assert!((right_outer_px - 3663.0).abs() < 1e-3, "right_outer_px={right_outer_px}");
    assert!((bottom_px - 967.0).abs() < 1e-3, "bottom_px={bottom_px}");

    // Case B: 3666 -> 3712 (46px right padding, AV1 64px superblock alignment).
    let crop_b = CropRect::new(0, 0, 3666, 968);
    let buf_b = BufferExtent::new(3712, 1024);
    let left_b = compute_slice_uv_params(crop_b, buf_b, EyeHalf::LeftHalf);
    let right_b = compute_slice_uv_params(crop_b, buf_b, EyeHalf::RightHalf);

    let left_b_max_px = sample_uv([1.0, 0.5], &left_b)[0] * buf_b.width as f32;
    let right_b_min_px = sample_uv([0.0, 0.5], &right_b)[0] * buf_b.width as f32;
    let right_b_max_px = sample_uv([1.0, 0.5], &right_b)[0] * buf_b.width as f32;
    assert!((left_b_max_px - 1832.5).abs() < 1e-3);
    assert!((right_b_min_px - 1833.5).abs() < 1e-3);
    assert!((right_b_max_px - 3665.0).abs() < 1e-3);

    // Non-zero crop origin (16, 16, 2080, 544) inside 2112x576 padded buffer.
    let crop_off = CropRect::new(16, 16, 2080, 544);
    let buf_off = BufferExtent::new(2112, 576);
    let full_off = compute_slice_uv_params(crop_off, buf_off, EyeHalf::Full);
    let tl = sample_uv([0.0, 0.0], &full_off);
    let br = sample_uv([1.0, 1.0], &full_off);
    assert!((tl[0] * 2112.0 - 16.5).abs() < 1e-3);
    assert!((tl[1] * 576.0 - 16.5).abs() < 1e-3);
    assert!((br[0] * 2112.0 - 2079.0).abs() < 1e-3);
    assert!((br[1] * 576.0 - 543.0).abs() < 1e-3);

    // CropRect fallback priority: AImage > AMediaFormat (inclusive) > negotiated (valid_w, valid_h).
    let buf = BufferExtent::new(2112, 576);
    let fmt_crop = CropRect::from_inclusive(0, 0, 2063, 527);
    assert_eq!(fmt_crop, CropRect::new(0, 0, 2064, 528));
    assert_eq!(
        CropRect::resolve_with_fallback(None, Some(fmt_crop), 2064, 528, buf),
        fmt_crop
    );
    assert_eq!(
        CropRect::resolve_with_fallback(
            Some(CropRect::new(0, 0, 0, 0)), // invalid zero crop falls through
            None,
            2064,
            528,
            buf
        ),
        CropRect::new(0, 0, 2064, 528)
    );

    // Keep the decoder's origin, cap an oversized crop and never expand a smaller one.
    let padded_crop = CropRect::new(16, 8, 2096, 568);
    let valid_crop = CropRect::new(16, 8, 2080, 536);
    assert_eq!(
        CropRect::resolve_with_fallback(Some(padded_crop), Some(fmt_crop), 2064, 528, buf),
        valid_crop,
    );
    assert_eq!(
        CropRect::resolve_with_fallback(None, Some(padded_crop), 2064, 528, buf),
        valid_crop,
    );
    assert_eq!(
        CropRect::resolve_with_fallback(Some(valid_crop), None, 2080, 544, buf),
        valid_crop,
    );
}

#[test]
fn per_eye_strips_keep_black_encoder_padding_out_of_the_seam() {
    for overlap in [0, 16] {
        let req = SlicePlanRequest::per_eye_horizontal_strips(3664, 1920, 2, 32, overlap);
        let slices = SlicePlanner::plan(&req).unwrap();
        assert_eq!(slices.len(), 4);
        for eye in [SliceEyeTarget::Left, SliceEyeTarget::Right] {
            for y in 952..968 {
                let mut luma = 0.0;
                for slice in slices.iter().filter(|s| s.eye_target == eye) {
                    let rect = slice.frame_rect;
                    if !(rect.y..rect.bottom()).contains(&y) {
                        continue;
                    }
                    let buf = BufferExtent::new(slice.encoded_width, slice.encoded_height);
                    let crop = CropRect::resolve_with_fallback(
                        Some(CropRect::new(0, 0, buf.width, buf.height)),
                        None,
                        rect.width,
                        rect.height,
                        buf,
                    );
                    let uv = compute_slice_uv_params(crop, buf, EyeHalf::Full);
                    let local_y = (y - rect.y) as f32 + 0.5;
                    let sample_y = sample_uv([0.5, local_y / rect.height as f32], &uv)[1]
                        * buf.height as f32;
                    // Bilinear sample of a white strip followed by black alignment padding.
                    let sample_luma = (rect.height as f32 + 0.5 - sample_y).clamp(0.0, 1.0);
                    luma += sample_luma * evaluate_feather_weight(
                        rect.width as f32 * 0.5,
                        local_y,
                        rect.width as f32,
                        rect.height as f32,
                        slice.overlap_band_px,
                        12,
                    );
                }
                assert!((luma - 1.0).abs() < 1e-3, "{eye:?} row {y}, overlap {overlap}: {luma}");
            }
        }
    }
}
