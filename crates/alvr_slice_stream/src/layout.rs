// SPDX-License-Identifier: GPL-3.0-or-later
//
// Adapted from WiVRn (server/encoder/encoder_settings.cpp) for alvr-slice-stream.
// Copyright (C) 2022 Guillaume Meunier <guillaume.meunier@centraliens.net>
// Copyright (C) 2022 Patrick Nicolas <patricknicolas@laposte.net>
// Copyright (C) 2026 alvr-slice-stream contributors

use core::fmt;
use serde::{Deserialize, Serialize};

/// Maximum number of concurrent spatial slices supported by the wire protocol and server pool.
pub const MAX_SLICES: usize = 8;

/// Default minimum hardware encoder surface dimension (pixels).
pub const DEFAULT_MIN_ENCODED_DIM: u32 = 16;

/// Default maximum hardware encoder surface dimension (pixels).
pub const DEFAULT_MAX_ENCODED_DIM: u32 = 8192;

/// Target stereo view covered by a slice in full side-by-side (SBS) coordinates.
#[repr(u8)]
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum SliceEyeTarget {
    /// Contained strictly inside the left eye half `[0..eye_split_x, 0..frame_height)`.
    Left = 0,
    /// Contained strictly inside the right eye half `[eye_split_x..frame_width, 0..frame_height)`.
    Right = 1,
    /// Spans both eyes `[0..frame_width, y0..y1)` (MVP-B full-width horizontal strips).
    BothEyesSbs = 2,
}

/// Supported spatial slice partitioning strategies.
#[repr(u8)]
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum SliceLayoutMode {
    /// MVP-A: 2 slices (left eye and right eye) with zero overlap across the stereo seam.
    EyeSplit2 = 0,
    /// MVP-B: `rows` full-width horizontal strips spanning both eyes (`BothEyesSbs`).
    FullFrameHorizontalStrips = 1,
    /// `2 * rows` slices: each eye independently split into `rows` horizontal strips.
    PerEyeHorizontalStrips = 2,
    /// `2 * cols * rows` slices: generalized 2D tile grid inside each eye.
    PerEyeTileGrid = 3,
}

/// Explicit color space & range contract signaled via encoder VUI and client `AMediaFormat`.
#[repr(u8)]
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum SliceColorSpace {
    Bt709Full = 0,
    Bt709Limited = 1,
    Bt2020PqFull = 2,
    Bt2020PqLimited = 3,
}

impl SliceColorSpace {
    /// Returns `true` when full-range `[0, 255]` / `[0, 1023]` YUV encoding is used.
    #[must_use]
    pub const fn is_full_range(self) -> bool {
        matches!(self, Self::Bt709Full | Self::Bt2020PqFull)
    }

    /// Returns `true` for BT.2020 / PQ HDR color spaces.
    #[must_use]
    pub const fn is_hdr(self) -> bool {
        matches!(self, Self::Bt2020PqFull | Self::Bt2020PqLimited)
    }
}

/// Pixel rectangle in unified full-SBS post-FFR framebuffer coordinates `[0..W, 0..H)`.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SliceRect {
    /// Origin X in full-SBS framebuffer pixels (always even for 4:2:0 chroma alignment).
    pub x: u32,
    /// Origin Y in full-SBS framebuffer pixels (always even for 4:2:0 chroma alignment).
    pub y: u32,
    /// Valid pre-alignment content width (`src_w == dst_w`).
    pub width: u32,
    /// Valid pre-alignment content height (`src_h == dst_h`).
    pub height: u32,
}

impl SliceRect {
    /// Exclusive right X coordinate (`x + width`).
    #[must_use]
    pub const fn right(self) -> u32 {
        self.x + self.width
    }

    /// Exclusive bottom Y coordinate (`y + height`).
    #[must_use]
    pub const fn bottom(self) -> u32 {
        self.y + self.height
    }

    /// Valid pixel area (`width * height`) in 64-bit arithmetic.
    #[must_use]
    pub const fn area(self) -> u64 {
        (self.width as u64) * (self.height as u64)
    }
}

/// Immutable per-slice geometry and static post-FFR bitrate weight negotiated for a session.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct SliceDescriptor {
    pub slice_id: u8,
    pub eye_target: SliceEyeTarget,
    /// Exact source box on server and destination rect on client in full-SBS `[0..W, 0..H)` space.
    /// Carries valid pre-alignment dimensions (`valid_width = frame_rect.width`,
    /// `valid_height = frame_rect.height`).
    pub frame_rect: SliceRect,
    /// Codec-aligned encoder/decoder surface width (`align_up(frame_rect.width, align_px)`).
    pub encoded_width: u32,
    /// Codec-aligned encoder/decoder surface height (`align_up(frame_rect.height, align_px)`).
    pub encoded_height: u32,
    /// Full shared overlap intersection width `O` (NOT half-extension) on
    /// `[left, top, right, bottom]`.
    ///
    /// Invariant: for horizontally adjacent slices `A` (left) and `B` (right),
    /// `A.frame_rect.right() - B.frame_rect.x == A.overlap_band_px[2] == B.overlap_band_px[0]`.
    /// Always `0` on outer frame edges and on the L/R stereo seam.
    pub overlap_band_px: [u16; 4],
    /// Normalized static bitrate weight derived strictly from post-FFR pixel area.
    pub base_bitrate_weight: f32,
}

/// Input parameters for deterministic slice layout computation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlicePlanRequest {
    /// Full post-FFR side-by-side framebuffer width (`2 * eye_w`).
    pub frame_width: u32,
    /// Full post-FFR framebuffer height (`eye_h`).
    pub frame_height: u32,
    pub mode: SliceLayoutMode,
    /// Horizontal tile columns per eye (used by `PerEyeTileGrid`; ignored by other modes).
    pub cols: u8,
    /// Vertical rows (total rows for `FullFrameHorizontalStrips`; rows per eye for per-eye modes).
    pub rows: u8,
    /// Codec surface alignment quantum in pixels (`16` for H.264, `32` for HEVC/NVENC, `64` for AV1).
    pub align_px: u32,
    /// Requested full interior overlap band width `O` in pixels (e.g. `0`, `16`, `32`).
    pub overlap_px: u16,
    /// Hardware minimum allowed encoded surface width.
    pub min_encoded_width: u32,
    /// Hardware minimum allowed encoded surface height.
    pub min_encoded_height: u32,
    /// Hardware maximum allowed encoded surface width.
    pub max_encoded_width: u32,
    /// Hardware maximum allowed encoded surface height.
    pub max_encoded_height: u32,
}

impl SlicePlanRequest {
    /// Convenience request for MVP-A 2-eye split (`overlap_px = 0`).
    #[must_use]
    pub const fn eye_split_2(frame_width: u32, frame_height: u32, align_px: u32) -> Self {
        Self {
            frame_width,
            frame_height,
            mode: SliceLayoutMode::EyeSplit2,
            cols: 1,
            rows: 1,
            align_px,
            overlap_px: 0,
            min_encoded_width: DEFAULT_MIN_ENCODED_DIM,
            min_encoded_height: DEFAULT_MIN_ENCODED_DIM,
            max_encoded_width: DEFAULT_MAX_ENCODED_DIM,
            max_encoded_height: DEFAULT_MAX_ENCODED_DIM,
        }
    }

    /// Convenience request for MVP-B full-width horizontal strips spanning both eyes.
    #[must_use]
    pub const fn full_frame_horizontal_strips(
        frame_width: u32,
        frame_height: u32,
        rows: u8,
        align_px: u32,
        overlap_px: u16,
    ) -> Self {
        Self {
            frame_width,
            frame_height,
            mode: SliceLayoutMode::FullFrameHorizontalStrips,
            cols: 1,
            rows,
            align_px,
            overlap_px,
            min_encoded_width: DEFAULT_MIN_ENCODED_DIM,
            min_encoded_height: DEFAULT_MIN_ENCODED_DIM,
            max_encoded_width: DEFAULT_MAX_ENCODED_DIM,
            max_encoded_height: DEFAULT_MAX_ENCODED_DIM,
        }
    }

    /// Convenience request for per-eye horizontal strips (`2 * rows_per_eye` slices).
    #[must_use]
    pub const fn per_eye_horizontal_strips(
        frame_width: u32,
        frame_height: u32,
        rows_per_eye: u8,
        align_px: u32,
        overlap_px: u16,
    ) -> Self {
        Self {
            frame_width,
            frame_height,
            mode: SliceLayoutMode::PerEyeHorizontalStrips,
            cols: 1,
            rows: rows_per_eye,
            align_px,
            overlap_px,
            min_encoded_width: DEFAULT_MIN_ENCODED_DIM,
            min_encoded_height: DEFAULT_MIN_ENCODED_DIM,
            max_encoded_width: DEFAULT_MAX_ENCODED_DIM,
            max_encoded_height: DEFAULT_MAX_ENCODED_DIM,
        }
    }

    /// Convenience request for generalized 2D tile grid per eye (`2 * cols_per_eye * rows_per_eye`).
    #[must_use]
    pub const fn per_eye_tile_grid(
        frame_width: u32,
        frame_height: u32,
        cols_per_eye: u8,
        rows_per_eye: u8,
        align_px: u32,
        overlap_px: u16,
    ) -> Self {
        Self {
            frame_width,
            frame_height,
            mode: SliceLayoutMode::PerEyeTileGrid,
            cols: cols_per_eye,
            rows: rows_per_eye,
            align_px,
            overlap_px,
            min_encoded_width: DEFAULT_MIN_ENCODED_DIM,
            min_encoded_height: DEFAULT_MIN_ENCODED_DIM,
            max_encoded_width: DEFAULT_MAX_ENCODED_DIM,
            max_encoded_height: DEFAULT_MAX_ENCODED_DIM,
        }
    }
}

/// Errors produced when validating or computing a slice layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SlicePlanError {
    InvalidFrameDimensions {
        width: u32,
        height: u32,
    },
    InvalidGridDimensions {
        cols: u8,
        rows: u8,
    },
    SliceCountOutOfRange {
        count: usize,
        max: usize,
    },
    InvalidAlignment {
        align_px: u32,
    },
    InvalidHardwareBounds {
        min_width: u32,
        max_width: u32,
        min_height: u32,
        max_height: u32,
    },
    EmptySlice {
        slice_id: u8,
    },
    BelowHardwareMin {
        slice_id: u8,
        encoded_width: u32,
        encoded_height: u32,
        min_width: u32,
        min_height: u32,
    },
    ExceedsHardwareMax {
        slice_id: u8,
        encoded_width: u32,
        encoded_height: u32,
        max_width: u32,
        max_height: u32,
    },
}

impl fmt::Display for SlicePlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidFrameDimensions { width, height } => {
                write!(f, "invalid frame dimensions {width}x{height}")
            }
            Self::InvalidGridDimensions { cols, rows } => {
                write!(f, "invalid grid dimensions {cols}x{rows}")
            }
            Self::SliceCountOutOfRange { count, max } => {
                write!(f, "requested slice count {count} is outside 1..={max}")
            }
            Self::InvalidAlignment { align_px } => {
                write!(f, "alignment {align_px} must be a non-zero even integer")
            }
            Self::InvalidHardwareBounds {
                min_width,
                max_width,
                min_height,
                max_height,
            } => write!(
                f,
                "invalid hardware encoder bounds ({min_width}..={max_width}) x ({min_height}..={max_height})"
            ),
            Self::EmptySlice { slice_id } => {
                write!(f, "slice {slice_id} collapsed to zero width or height")
            }
            Self::BelowHardwareMin {
                slice_id,
                encoded_width,
                encoded_height,
                min_width,
                min_height,
            } => write!(
                f,
                "slice {slice_id} encoded size {encoded_width}x{encoded_height} is below hardware min {min_width}x{min_height}"
            ),
            Self::ExceedsHardwareMax {
                slice_id,
                encoded_width,
                encoded_height,
                max_width,
                max_height,
            } => write!(
                f,
                "slice {slice_id} encoded size {encoded_width}x{encoded_height} exceeds hardware max {max_width}x{max_height}"
            ),
        }
    }
}

impl std::error::Error for SlicePlanError {}

/// Rounds `value` up to the nearest multiple of `alignment` (saturating at `u32::MAX`).
#[must_use]
pub const fn align_up(value: u32, alignment: u32) -> u32 {
    if alignment <= 1 {
        return value;
    }
    let val = value as u64;
    let align = alignment as u64;
    let aligned = val.div_ceil(align).saturating_mul(align);
    if aligned > u32::MAX as u64 {
        u32::MAX
    } else {
        aligned as u32
    }
}

/// Deterministic spatial slice layout planner shared identically by server and client.
pub struct SlicePlanner;

impl SlicePlanner {
    /// Computes an aligned, overlap-symmetric slice layout for `req`.
    ///
    /// Guarantees:
    /// - 100% coverage of `[0..req.frame_width, 0..req.frame_height)` with zero out-of-bounds rects.
    /// - Every slice origin `(x, y)` is even (`& !1`) for 4:2:0 chroma and D3D11 NV12/P010 safety.
    /// - Overlap expansion occurs strictly along interior intra-eye seams and never crosses outer
    ///   framebuffer bounds or the L/R stereo seam.
    /// - Pairwise `overlap_band_px` is algebraically symmetric across shared edges.
    /// - `base_bitrate_weight` sums to `1.0` based strictly on post-FFR pixel area.
    pub fn plan(req: &SlicePlanRequest) -> Result<Vec<SliceDescriptor>, SlicePlanError> {
        if req.frame_width < 4 || req.frame_height < 2 {
            return Err(SlicePlanError::InvalidFrameDimensions {
                width: req.frame_width,
                height: req.frame_height,
            });
        }
        if req.align_px == 0 || !req.align_px.is_multiple_of(2) {
            return Err(SlicePlanError::InvalidAlignment {
                align_px: req.align_px,
            });
        }
        if req.min_encoded_width == 0
            || req.min_encoded_height == 0
            || req.min_encoded_width > req.max_encoded_width
            || req.min_encoded_height > req.max_encoded_height
        {
            return Err(SlicePlanError::InvalidHardwareBounds {
                min_width: req.min_encoded_width,
                max_width: req.max_encoded_width,
                min_height: req.min_encoded_height,
                max_height: req.max_encoded_height,
            });
        }

        let mut slices = Vec::new();
        match req.mode {
            SliceLayoutMode::EyeSplit2 => {
                // Stereo seam snapped to even pixel so right-eye origin is always chroma-aligned.
                let eye_split_x = (req.frame_width / 2) & !1;
                if eye_split_x == 0 || eye_split_x >= req.frame_width {
                    return Err(SlicePlanError::InvalidFrameDimensions {
                        width: req.frame_width,
                        height: req.frame_height,
                    });
                }
                plan_region(
                    &mut slices,
                    SliceEyeTarget::Left,
                    0,
                    eye_split_x,
                    0,
                    req.frame_height,
                    1,
                    1,
                    0,
                    req,
                )?;
                plan_region(
                    &mut slices,
                    SliceEyeTarget::Right,
                    eye_split_x,
                    req.frame_width,
                    0,
                    req.frame_height,
                    1,
                    1,
                    0,
                    req,
                )?;
            }
            SliceLayoutMode::FullFrameHorizontalStrips => {
                if req.rows == 0 {
                    return Err(SlicePlanError::InvalidGridDimensions {
                        cols: 1,
                        rows: req.rows,
                    });
                }
                let total = req.rows as usize;
                if total > MAX_SLICES {
                    return Err(SlicePlanError::SliceCountOutOfRange {
                        count: total,
                        max: MAX_SLICES,
                    });
                }
                plan_region(
                    &mut slices,
                    SliceEyeTarget::BothEyesSbs,
                    0,
                    req.frame_width,
                    0,
                    req.frame_height,
                    1,
                    req.rows,
                    req.overlap_px,
                    req,
                )?;
            }
            SliceLayoutMode::PerEyeHorizontalStrips => {
                if req.rows == 0 {
                    return Err(SlicePlanError::InvalidGridDimensions {
                        cols: 1,
                        rows: req.rows,
                    });
                }
                let total = 2usize * (req.rows as usize);
                if total > MAX_SLICES {
                    return Err(SlicePlanError::SliceCountOutOfRange {
                        count: total,
                        max: MAX_SLICES,
                    });
                }
                let eye_split_x = (req.frame_width / 2) & !1;
                if eye_split_x == 0 || eye_split_x >= req.frame_width {
                    return Err(SlicePlanError::InvalidFrameDimensions {
                        width: req.frame_width,
                        height: req.frame_height,
                    });
                }
                plan_region(
                    &mut slices,
                    SliceEyeTarget::Left,
                    0,
                    eye_split_x,
                    0,
                    req.frame_height,
                    1,
                    req.rows,
                    req.overlap_px,
                    req,
                )?;
                plan_region(
                    &mut slices,
                    SliceEyeTarget::Right,
                    eye_split_x,
                    req.frame_width,
                    0,
                    req.frame_height,
                    1,
                    req.rows,
                    req.overlap_px,
                    req,
                )?;
            }
            SliceLayoutMode::PerEyeTileGrid => {
                if req.cols == 0 || req.rows == 0 {
                    return Err(SlicePlanError::InvalidGridDimensions {
                        cols: req.cols,
                        rows: req.rows,
                    });
                }
                let total = 2usize * (req.cols as usize) * (req.rows as usize);
                if total > MAX_SLICES {
                    return Err(SlicePlanError::SliceCountOutOfRange {
                        count: total,
                        max: MAX_SLICES,
                    });
                }
                let eye_split_x = (req.frame_width / 2) & !1;
                if eye_split_x == 0 || eye_split_x >= req.frame_width {
                    return Err(SlicePlanError::InvalidFrameDimensions {
                        width: req.frame_width,
                        height: req.frame_height,
                    });
                }
                plan_region(
                    &mut slices,
                    SliceEyeTarget::Left,
                    0,
                    eye_split_x,
                    0,
                    req.frame_height,
                    req.cols,
                    req.rows,
                    req.overlap_px,
                    req,
                )?;
                plan_region(
                    &mut slices,
                    SliceEyeTarget::Right,
                    eye_split_x,
                    req.frame_width,
                    0,
                    req.frame_height,
                    req.cols,
                    req.rows,
                    req.overlap_px,
                    req,
                )?;
            }
        }

        // Normalize base_bitrate_weight strictly from post-FFR pixel area (Revision #5c).
        let total_area: u64 = slices.iter().map(|s| s.frame_rect.area()).sum();
        debug_assert!(total_area > 0);
        let mut weight_sum = 0.0f64;
        for s in &mut slices {
            let w = (s.frame_rect.area() as f64) / (total_area as f64);
            s.base_bitrate_weight = w as f32;
            weight_sum += s.base_bitrate_weight as f64;
        }
        if let Some(last) = slices.last_mut() {
            // Absorb f32 rounding residual on the final slice so weights sum cleanly to 1.0.
            let residual = 1.0 - weight_sum;
            last.base_bitrate_weight = ((last.base_bitrate_weight as f64) + residual) as f32;
        }

        Ok(slices)
    }
}

/// Computes `cols + 1` monotonically increasing nominal cut positions spanning `[start, end]`,
/// snapping all interior cuts to even pixels so 4:2:0 chroma blocks are never split mid-pixel.
fn compute_nominal_cuts(start: u32, end: u32, count: u8) -> Vec<u32> {
    let n = count as usize;
    let span = (end - start) as u64;
    let mut cuts = Vec::with_capacity(n + 1);
    cuts.push(start);
    for i in 1..n {
        let raw = start + ((i as u64 * span) / (n as u64)) as u32;
        cuts.push((raw & !1).clamp(start, end));
    }
    cuts.push(end);
    cuts
}

/// Splits requested overlap band `overlap_px` into even `(before, after)` extensions.
const fn split_even_overlap(overlap_px: u16) -> (u32, u32) {
    let total_even = (overlap_px as u32) & !1;
    let before = (total_even / 2) & !1;
    let after = total_even.saturating_sub(before) & !1;
    (before, after)
}

#[allow(clippy::too_many_arguments)]
fn plan_region(
    out: &mut Vec<SliceDescriptor>,
    eye_target: SliceEyeTarget,
    reg_x0: u32,
    reg_x1: u32,
    reg_y0: u32,
    reg_y1: u32,
    cols: u8,
    rows: u8,
    overlap_px: u16,
    req: &SlicePlanRequest,
) -> Result<(), SlicePlanError> {
    let x_cuts = compute_nominal_cuts(reg_x0, reg_x1, cols);
    let y_cuts = compute_nominal_cuts(reg_y0, reg_y1, rows);
    let (pad_before, pad_after) = split_even_overlap(overlap_px);

    let cols_usize = cols as usize;
    let rows_usize = rows as usize;
    let base_idx = out.len();

    let mut rects = Vec::with_capacity(cols_usize * rows_usize);
    for r in 0..rows_usize {
        for c in 0..cols_usize {
            let nom_x0 = x_cuts[c];
            let nom_x1 = x_cuts[c + 1];
            let nom_y0 = y_cuts[r];
            let nom_y1 = y_cuts[r + 1];

            // Clamp expansion to at most half of each neighbor's nominal span so 3 tiles
            // never triple-overlap on a single pixel even on tiny test frames.
            let pad_l = if c > 0 {
                let prev_span = nom_x0.saturating_sub(x_cuts[c - 1]);
                pad_before.min((prev_span / 2) & !1)
            } else {
                0
            };
            let pad_r = if c + 1 < cols_usize {
                let next_span = x_cuts[c + 2].saturating_sub(nom_x1);
                pad_after.min((next_span / 2) & !1)
            } else {
                0
            };
            let pad_t = if r > 0 {
                let prev_span = nom_y0.saturating_sub(y_cuts[r - 1]);
                pad_before.min((prev_span / 2) & !1)
            } else {
                0
            };
            let pad_b = if r + 1 < rows_usize {
                let next_span = y_cuts[r + 2].saturating_sub(nom_y1);
                pad_after.min((next_span / 2) & !1)
            } else {
                0
            };

            let src_x0 = (nom_x0.saturating_sub(pad_l).max(reg_x0)) & !1;
            let src_y0 = (nom_y0.saturating_sub(pad_t).max(reg_y0)) & !1;
            let src_x1 = nom_x1.saturating_add(pad_r).min(reg_x1);
            let src_y1 = nom_y1.saturating_add(pad_b).min(reg_y1);

            let width = src_x1.saturating_sub(src_x0);
            let height = src_y1.saturating_sub(src_y0);
            let slice_id = (base_idx + r * cols_usize + c) as u8;
            if width == 0 || height == 0 {
                return Err(SlicePlanError::EmptySlice { slice_id });
            }

            rects.push(SliceRect {
                x: src_x0,
                y: src_y0,
                width,
                height,
            });
        }
    }

    for r in 0..rows_usize {
        for c in 0..cols_usize {
            let idx = r * cols_usize + c;
            let rect = rects[idx];
            let slice_id = (base_idx + idx) as u8;

            // Compute exact pairwise full overlap intersection width O on [L, T, R, B].
            let ov_l = if c > 0 {
                let left_nb = rects[r * cols_usize + (c - 1)];
                left_nb.right().saturating_sub(rect.x)
            } else {
                0
            };
            let ov_r = if c + 1 < cols_usize {
                let right_nb = rects[r * cols_usize + (c + 1)];
                rect.right().saturating_sub(right_nb.x)
            } else {
                0
            };
            let ov_t = if r > 0 {
                let top_nb = rects[(r - 1) * cols_usize + c];
                top_nb.bottom().saturating_sub(rect.y)
            } else {
                0
            };
            let ov_b = if r + 1 < rows_usize {
                let bot_nb = rects[(r + 1) * cols_usize + c];
                rect.bottom().saturating_sub(bot_nb.y)
            } else {
                0
            };

            let encoded_width = align_up(rect.width, req.align_px);
            let encoded_height = align_up(rect.height, req.align_px);

            if encoded_width < req.min_encoded_width || encoded_height < req.min_encoded_height {
                return Err(SlicePlanError::BelowHardwareMin {
                    slice_id,
                    encoded_width,
                    encoded_height,
                    min_width: req.min_encoded_width,
                    min_height: req.min_encoded_height,
                });
            }
            if encoded_width > req.max_encoded_width || encoded_height > req.max_encoded_height {
                return Err(SlicePlanError::ExceedsHardwareMax {
                    slice_id,
                    encoded_width,
                    encoded_height,
                    max_width: req.max_encoded_width,
                    max_height: req.max_encoded_height,
                });
            }

            out.push(SliceDescriptor {
                slice_id,
                eye_target,
                frame_rect: rect,
                encoded_width,
                encoded_height,
                overlap_band_px: [
                    ov_l.min(u16::MAX as u32) as u16,
                    ov_t.min(u16::MAX as u32) as u16,
                    ov_r.min(u16::MAX as u32) as u16,
                    ov_b.min(u16::MAX as u32) as u16,
                ],
                base_bitrate_weight: 0.0,
            });
        }
    }

    Ok(())
}
