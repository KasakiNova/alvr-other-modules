// SPDX-License-Identifier: GPL-3.0-or-later
//
// Copyright (C) 2026 alvr-slice-stream contributors

//! C11 ABI exports matching `cpp/include/alvr_slice_stream_capi.h`.
//!
//! Enabled via Cargo feature `c-api`. Every `extern "C"` entry point validates
//! pointers and enum discriminants and never unwinds across the FFI boundary.

use crate::{
    bitrate::{BitrateConfig, BitrateDistributor},
    idr::active_mask_for_count,
    layout::{
        MAX_SLICES, SliceColorSpace, SliceLayoutMode, SlicePlanRequest, SlicePlanner, SliceRect,
    },
};

/// Maximum concurrent spatial slices supported by the C ABI.
pub const ALVR_SLICE_MAX_COUNT: usize = MAX_SLICES;

/// Status codes returned by C ABI helper functions (mirrors `AlvrSliceStatus`).
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlvrSliceStatus {
    Ok = 0,
    ErrNullPtr = -1,
    ErrInvalidArg = -2,
    ErrPlanFailed = -3,
}

/// Pixel rectangle in unified full side-by-side (SBS) post-FFR framebuffer coordinates.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AlvrSliceRectC {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl From<SliceRect> for AlvrSliceRectC {
    fn from(r: SliceRect) -> Self {
        Self {
            x: r.x,
            y: r.y,
            width: r.width,
            height: r.height,
        }
    }
}

/// Per-slice geometry and static post-FFR bitrate weight descriptor.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AlvrSliceDescriptorC {
    pub slice_id: u8,
    pub eye_target: u8,
    pub overlap_band_px: [u16; 4],
    pub frame_rect: AlvrSliceRectC,
    pub encoded_width: u32,
    pub encoded_height: u32,
    pub base_bitrate_weight: f32,
}

/// Negotiated multi-slice encoder configuration passed across Rust <-> C++ FFI.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AlvrSliceConfigC {
    pub enabled: bool,
    pub slice_count: u8,
    pub color_space: u8,
    pub reserved: u8,
    pub slices: [AlvrSliceDescriptorC; ALVR_SLICE_MAX_COUNT],
}

/// Input parameters for C ABI layout planning.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AlvrSlicePlanRequestC {
    pub frame_width: u32,
    pub frame_height: u32,
    pub mode: u8,
    pub cols: u8,
    pub rows: u8,
    pub color_space: u8,
    pub align_px: u32,
    pub overlap_px: u16,
    pub reserved: u16,
    pub min_encoded_width: u32,
    pub min_encoded_height: u32,
    pub max_encoded_width: u32,
    pub max_encoded_height: u32,
}

/// Per-slice bitrate distribution output returned by the C ABI bitrate helper.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AlvrSliceBitrateUpdateC {
    pub slice_count: u8,
    pub reserved: [u8; 3],
    pub reconfigure_mask: u32,
    pub target_bps: [u64; ALVR_SLICE_MAX_COUNT],
    pub weights: [f32; ALVR_SLICE_MAX_COUNT],
}

fn decode_layout_mode(raw: u8) -> Option<SliceLayoutMode> {
    match raw {
        0 => Some(SliceLayoutMode::EyeSplit2),
        1 => Some(SliceLayoutMode::FullFrameHorizontalStrips),
        2 => Some(SliceLayoutMode::PerEyeHorizontalStrips),
        3 => Some(SliceLayoutMode::PerEyeTileGrid),
        _ => None,
    }
}

fn decode_color_space(raw: u8) -> Option<SliceColorSpace> {
    match raw {
        0 => Some(SliceColorSpace::Bt709Full),
        1 => Some(SliceColorSpace::Bt709Limited),
        2 => Some(SliceColorSpace::Bt2020PqFull),
        3 => Some(SliceColorSpace::Bt2020PqLimited),
        _ => None,
    }
}

/// Computes a deterministic multi-slice layout and writes it into `out_config`.
///
/// Returns `ALVR_SLICE_OK` (`0`) on success or a negative [`AlvrSliceStatus`] code on failure.
///
/// # Safety
/// `req` must point to a valid, properly aligned [`AlvrSlicePlanRequestC`] and `out_config`
/// must point to writable, properly aligned [`AlvrSliceConfigC`] storage (or either may be null,
/// in which case [`AlvrSliceStatus::ErrNullPtr`] is returned).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn alvr_slice_plan_layout(
    req: *const AlvrSlicePlanRequestC,
    out_config: *mut AlvrSliceConfigC,
) -> i32 {
    if req.is_null() || out_config.is_null() {
        return AlvrSliceStatus::ErrNullPtr as i32;
    }

    // SAFETY: Non-null checked above; caller guarantees valid aligned pointers per C ABI contract.
    let req_ref = unsafe { &*req };

    let Some(mode) = decode_layout_mode(req_ref.mode) else {
        return AlvrSliceStatus::ErrInvalidArg as i32;
    };
    let Some(color_space) = decode_color_space(req_ref.color_space) else {
        return AlvrSliceStatus::ErrInvalidArg as i32;
    };

    let plan_req = SlicePlanRequest {
        frame_width: req_ref.frame_width,
        frame_height: req_ref.frame_height,
        mode,
        cols: req_ref.cols,
        rows: req_ref.rows,
        align_px: req_ref.align_px,
        overlap_px: req_ref.overlap_px,
        min_encoded_width: req_ref.min_encoded_width,
        min_encoded_height: req_ref.min_encoded_height,
        max_encoded_width: req_ref.max_encoded_width,
        max_encoded_height: req_ref.max_encoded_height,
    };

    let Ok(slices) = SlicePlanner::plan(&plan_req) else {
        return AlvrSliceStatus::ErrPlanFailed as i32;
    };
    if slices.is_empty() || slices.len() > ALVR_SLICE_MAX_COUNT {
        return AlvrSliceStatus::ErrPlanFailed as i32;
    }

    let mut config = AlvrSliceConfigC {
        enabled: true,
        slice_count: slices.len() as u8,
        color_space: color_space as u8,
        reserved: 0,
        slices: [AlvrSliceDescriptorC::default(); ALVR_SLICE_MAX_COUNT],
    };

    for (idx, desc) in slices.iter().enumerate() {
        config.slices[idx] = AlvrSliceDescriptorC {
            slice_id: desc.slice_id,
            eye_target: desc.eye_target as u8,
            overlap_band_px: desc.overlap_band_px,
            frame_rect: desc.frame_rect.into(),
            encoded_width: desc.encoded_width,
            encoded_height: desc.encoded_height,
            base_bitrate_weight: desc.base_bitrate_weight,
        };
    }

    // SAFETY: Non-null checked above; caller guarantees writable storage.
    unsafe {
        out_config.write(config);
    }

    AlvrSliceStatus::Ok as i32
}

/// Distributes `total_bps` across `config->slice_count` slices strictly by post-FFR pixel area
/// (no duplicate foveation multiplier), clamping each slice to `>= min_slice_bps`.
///
/// # Safety
/// `config` must point to a valid [`AlvrSliceConfigC`] and `out_update` must point to writable
/// [`AlvrSliceBitrateUpdateC`] storage (null pointers return [`AlvrSliceStatus::ErrNullPtr`]).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn alvr_slice_distribute_bitrate(
    config: *const AlvrSliceConfigC,
    total_bps: u64,
    min_slice_bps: u64,
    out_update: *mut AlvrSliceBitrateUpdateC,
) -> i32 {
    if config.is_null() || out_update.is_null() {
        return AlvrSliceStatus::ErrNullPtr as i32;
    }

    // SAFETY: Non-null checked above.
    let cfg = unsafe { &*config };
    let count = usize::from(cfg.slice_count);
    if count == 0 || count > ALVR_SLICE_MAX_COUNT {
        return AlvrSliceStatus::ErrInvalidArg as i32;
    }

    let mut slice_ids = [0u8; ALVR_SLICE_MAX_COUNT];
    let mut areas = [0u64; ALVR_SLICE_MAX_COUNT];
    for i in 0..count {
        let s = &cfg.slices[i];
        slice_ids[i] = s.slice_id;
        areas[i] = u64::from(s.frame_rect.width) * u64::from(s.frame_rect.height);
    }

    let bitrate_cfg = BitrateConfig {
        ema_alpha: 0.0,
        min_slice_bps,
        ..BitrateConfig::default()
    };

    let mut distributor = BitrateDistributor::from_areas(&slice_ids[..count], &areas[..count], bitrate_cfg);
    let allocations = distributor.distribute(total_bps, 0.0);

    let mut update = AlvrSliceBitrateUpdateC {
        slice_count: count as u8,
        reserved: [0; 3],
        reconfigure_mask: 0,
        target_bps: [0; ALVR_SLICE_MAX_COUNT],
        weights: [0.0; ALVR_SLICE_MAX_COUNT],
    };

    for (idx, alloc) in allocations.iter().enumerate() {
        update.target_bps[idx] = alloc.target_bps;
        update.weights[idx] = alloc.weight;
        if alloc.should_reconfigure {
            update.reconfigure_mask |= 1u32 << idx;
        }
    }

    // SAFETY: Non-null checked above.
    unsafe {
        out_update.write(update);
    }

    AlvrSliceStatus::Ok as i32
}

/// Returns the active bitmask for `slice_count` slices (`0` for `0`, `u32::MAX` for `>= 32`).
#[unsafe(no_mangle)]
pub extern "C" fn alvr_slice_active_mask(slice_count: u8) -> u32 {
    active_mask_for_count(slice_count)
}
