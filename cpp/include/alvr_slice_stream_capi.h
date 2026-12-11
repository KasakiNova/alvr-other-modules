// SPDX-License-Identifier: GPL-3.0-or-later
//
// Copyright (C) 2026 alvr-slice-stream contributors

#ifndef ALVR_SLICE_STREAM_CAPI_H
#define ALVR_SLICE_STREAM_CAPI_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Maximum concurrent spatial slices supported by the C ABI and wire protocol. */
#define ALVR_SLICE_MAX_COUNT 8

/** Status codes returned by C ABI helper functions. */
typedef enum AlvrSliceStatus {
    ALVR_SLICE_OK = 0,
    ALVR_SLICE_ERR_NULL_PTR = -1,
    ALVR_SLICE_ERR_INVALID_ARG = -2,
    ALVR_SLICE_ERR_PLAN_FAILED = -3
} AlvrSliceStatus;

/** Pixel rectangle in unified full side-by-side (SBS) post-FFR framebuffer coordinates. */
typedef struct AlvrSliceRectC {
    uint32_t x;
    uint32_t y;
    uint32_t width;
    uint32_t height;
} AlvrSliceRectC;

/** Per-slice geometry and static post-FFR bitrate weight descriptor. */
typedef struct AlvrSliceDescriptorC {
    uint8_t slice_id;
    uint8_t eye_target; /* 0 = Left, 1 = Right, 2 = BothEyesSbs */
    uint16_t overlap_band_px[4]; /* Full intersection width O on [left, top, right, bottom] */
    AlvrSliceRectC frame_rect;
    uint32_t encoded_width;
    uint32_t encoded_height;
    float base_bitrate_weight;
} AlvrSliceDescriptorC;

/** Negotiated multi-slice encoder configuration passed across Rust <-> C++ FFI. */
typedef struct AlvrSliceConfigC {
    bool enabled;
    uint8_t slice_count;
    uint8_t color_space; /* 0 = Bt709Full, 1 = Bt709Limited, 2 = Bt2020PqFull, 3 = Bt2020PqLimited */
    uint8_t reserved;
    AlvrSliceDescriptorC slices[ALVR_SLICE_MAX_COUNT];
} AlvrSliceConfigC;

/** Input parameters for C ABI layout planning. */
typedef struct AlvrSlicePlanRequestC {
    uint32_t frame_width;
    uint32_t frame_height;
    uint8_t mode; /* 0 = EyeSplit2, 1 = FullFrameHorizontalStrips, 2 = PerEyeHorizontalStrips, 3 = PerEyeTileGrid */
    uint8_t cols;
    uint8_t rows;
    uint8_t color_space;
    uint32_t align_px;
    uint16_t overlap_px;
    uint16_t reserved;
    uint32_t min_encoded_width;
    uint32_t min_encoded_height;
    uint32_t max_encoded_width;
    uint32_t max_encoded_height;
} AlvrSlicePlanRequestC;

/** Per-slice bitrate distribution output returned by C ABI bitrate helper. */
typedef struct AlvrSliceBitrateUpdateC {
    uint8_t slice_count;
    uint8_t reserved[3];
    uint32_t reconfigure_mask;
    uint64_t target_bps[ALVR_SLICE_MAX_COUNT];
    float weights[ALVR_SLICE_MAX_COUNT];
} AlvrSliceBitrateUpdateC;

/* --- Rust core C ABI exports (compiled with feature `c-api`) --- */

/**
 * Computes a deterministic multi-slice layout and fills `out_config`.
 * Returns `ALVR_SLICE_OK` (0) on success or a negative `AlvrSliceStatus` code on failure.
 */
int32_t alvr_slice_plan_layout(
    const AlvrSlicePlanRequestC* req,
    AlvrSliceConfigC* out_config
);

/**
 * Distributes `total_bps` across `config->slice_count` slices strictly by post-FFR pixel area
 * (no duplicate foveation multiplier), clamping each slice to `>= min_slice_bps`.
 */
int32_t alvr_slice_distribute_bitrate(
    const AlvrSliceConfigC* config,
    uint64_t total_bps,
    uint64_t min_slice_bps,
    AlvrSliceBitrateUpdateC* out_update
);

/**
 * Returns the active bitmask for `slice_count` slices (`0` for 0, `UINT32_MAX` for >= 32).
 */
uint32_t alvr_slice_active_mask(uint8_t slice_count);

/* --- ALVR server FFI seam declarations (gated under ALVR_SLICE_STREAM_GPL) --- */

/** Rust -> C++: request IDR only for slice bits set in `slice_mask` (`UINT32_MAX` = all). */
void RequestSliceIDR(uint32_t slice_mask);

/** C++ -> Rust: publish per-slice codec configuration NALs (VPS/SPS/PPS). */
void SetSliceVideoConfigNals(
    uint8_t slice_id,
    const uint8_t* buf,
    int32_t len,
    int32_t codec,
    uint32_t encoded_w,
    uint32_t encoded_h
);

/** C++ -> Rust: emit one slice; frame_index starts at 1 for each stream, independently of pose time. */
void VideoSendSlice(
    uint64_t target_timestamp_ns,
    uint64_t frame_index,
    uint8_t slice_id,
    uint8_t slice_count,
    bool is_idr,
    uint32_t encode_done_offset_us,
    const uint8_t* buf,
    int32_t len
);

#ifdef __cplusplus
}
#endif

#endif /* ALVR_SLICE_STREAM_CAPI_H */
