// SPDX-License-Identifier: GPL-3.0-or-later
//
// Adapted from WiVRn (server/encoder/video_encoder.h) for alvr-slice-stream.
// Copyright (C) 2022 Guillaume Meunier <guillaume.meunier@centraliens.net>
// Copyright (C) 2022 Patrick Nicolas <patricknicolas@laposte.net>
// Copyright (C) 2026 alvr-slice-stream contributors

#pragma once

#include "alvr_slice_stream_capi.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <d3d11.h>
#include <wrl/client.h>

class CD3DRender;
class VideoEncoder;
#endif

#ifdef __linux__
namespace alvr {
class VkContext;
class VkFrame;
class EncodePipeline;
namespace render {
    struct Output;
}
}
#endif

namespace alvr_slice_stream {

/// Number of double-buffered input slots per slice worker (decouples Phase 1 copy from Phase 2 encode).
constexpr uint32_t kNumSliceSlots = 2;

/// Minimum bitrate floor assigned to any individual slice encoder (500 kbps).
constexpr uint64_t kMinSliceBitrateBps = 500'000;

/// Relative bitrate delta required before reconfiguring a slice encoder (5%).
constexpr double kBitrateHysteresisRatio = 0.05;

/// Per-slice encoding directive passed from Phase 1 dispatch to Phase 2 worker.
struct SliceEncodeRequest {
    uint8_t slice_id = 0;
    uint8_t slice_count = 1;
    uint64_t frame_index = 0;
    uint64_t presentation_time_us = 0;
    uint64_t target_timestamp_ns = 0;
    uint64_t submit_time_us = 0;
    bool insert_idr = false;
    bool reconfigure_bitrate = false;
    uint64_t target_bps = 0;
    float framerate = 0.0f;
    uint32_t encoded_width = 0;
    uint32_t encoded_height = 0;
    uint8_t color_space = 0;
    uint32_t slot_index = 0;
    bool direct_input_ready = false;
    /// Fine-grained mutex guarding ONLY microsecond D3D11 submit/map/unmap calls (Rev #1).
    /// Hardware wait, bitstream lock, NAL parse, and VideoSendSlice MUST execute outside this lock.
    std::mutex* d3d_submit_mutex = nullptr;
};

// Some encoders return an earlier submission. Resolve their echoed codec token
// instead of labelling the bitstream with the request that drained it.
struct SliceEncodeStamp {
    uint64_t frame_index = 0;
    uint64_t target_timestamp_ns = 0;
    uint64_t submit_time_us = 0;
    bool insert_idr = false;
};

class SliceEncodeStamps {
public:
    void Store(const SliceEncodeRequest& req) {
        m_slots[req.frame_index % m_slots.size()] = {
            req.frame_index, req.target_timestamp_ns, req.submit_time_us, req.insert_idr
        };
    }

    const SliceEncodeStamp* Find(uint64_t frame_index) const {
        const auto& stamp = m_slots[frame_index % m_slots.size()];
        return frame_index != 0 && stamp.frame_index == frame_index ? &stamp : nullptr;
    }

private:
    std::array<SliceEncodeStamp, 64> m_slots {};
};

/// Per-slice IDR scheduler with independent cooldown timers and `slice_mask` partial recovery.
class SliceIdrState {
public:
    SliceIdrState();

    void Configure(uint8_t slice_count, uint64_t min_idr_interval_us);
    void OnStreamStart();

    /// Requests IDR for all bits set in `slice_mask` (`UINT32_MAX` = global IDR across active slices).
    void InsertSliceIDR(uint32_t slice_mask);

    /// Requests global IDR across all active slices.
    void InsertGlobalIDR();

    /// Returns bitmask of slices whose pending IDR is due at monotonic `now_us` and updates timers.
    uint32_t TakeDueIdrMask(uint64_t now_us);

    uint32_t ActiveMask() const;
    uint8_t SliceCount() const { return m_sliceCount; }

private:
    struct Slot {
        bool pending = false;
        bool has_sent = false;
        uint64_t last_idr_us = 0;
    };

    mutable std::mutex m_mutex;
    uint8_t m_sliceCount = 1;
    uint64_t m_minIdrIntervalUs = 100'000;
    std::array<Slot, ALVR_SLICE_MAX_COUNT> m_slots {};
};

/// Post-FFR pixel-area bitrate distributor with per-slice reconfigure hysteresis (Rev #5c).
///
/// Because ALVR's FFR pass compresses peripheral regions before encoding, post-FFR pixel area
/// already reflects foveation density; no duplicate foveation weight multiplier is applied.
class SliceBitrateSplitter {
public:
    void Configure(const AlvrSliceConfigC& config);
    void Reset();

    /// Distributes `(total_bps, framerate)` across all active slices, filling `out_bps` and
    /// returning a bitmask of slices that crossed the 5% hysteresis threshold or saw an fps change.
    uint32_t Distribute(
        uint64_t total_bps,
        float framerate,
        std::array<uint64_t, ALVR_SLICE_MAX_COUNT>& out_bps
    );

private:
    uint8_t m_sliceCount = 0;
    std::array<double, ALVR_SLICE_MAX_COUNT> m_areaWeights {};
    std::array<uint64_t, ALVR_SLICE_MAX_COUNT> m_activeBps {};
    bool m_hasFramerate = false;
    float m_lastFramerate = 0.0f;
};

#ifdef _WIN32

/// Two-phase double-buffered D3D11 multi-slice encoder pool for Windows (`alvr_server_openvr`).
class Win32SliceEncoderPool {
public:
    Win32SliceEncoderPool();
    ~Win32SliceEncoderPool();

    Win32SliceEncoderPool(const Win32SliceEncoderPool&) = delete;
    Win32SliceEncoderPool& operator=(const Win32SliceEncoderPool&) = delete;

    /// Initializes `N` slice encoders (stepping down gracefully on consumer GPU session limits).
    /// Returns `true` when multi-slice encoding (`active_slice_count > 1`) is active, or `false`
    /// if the caller should fall back to ALVR's stock single-stream encoder.
    bool Initialize(
        std::shared_ptr<CD3DRender> d3d_render,
        const AlvrSliceConfigC& config,
        uint32_t full_width,
        uint32_t full_height
    );

    void Shutdown();

    /// Phase 1 (dispatch thread): extracts all `N` slice sub-rects into the next double-buffered
    /// ring slot via `CopySubresourceRegion`, flushes once, and wakes all `N` worker threads.
    void SubmitFrame(
        ID3D11Texture2D* staging_texture,
        uint64_t presentation_time_us,
        uint64_t target_timestamp_ns
    );

    /// Waits only until the *next* ring slot to be written is `Idle` (allowing frame `t+1`
    /// composition/copy to overlap with frame `t` encoding).
    void WaitForNextSlotReady();

    void OnStreamStart();
    void InsertIDR();
    void InsertSliceIDR(uint32_t slice_mask);

    uint8_t ActiveSliceCount() const { return m_config.slice_count; }
    bool IsInitialized() const { return m_initialized; }

private:
    enum class SlotState : uint8_t { Idle = 0, Ready = 1, Encoding = 2 };

    struct SliceWorker {
        uint8_t slice_id = 0;
        AlvrSliceDescriptorC desc {};
        std::shared_ptr<VideoEncoder> encoder;
        Microsoft::WRL::ComPtr<ID3D11Texture2D> input_textures[kNumSliceSlots];
        SlotState slot_state[kNumSliceSlots] = { SlotState::Idle, SlotState::Idle };
        SliceEncodeRequest slot_req[kNumSliceSlots] {};
        std::mutex mutex;
        std::condition_variable cv;
        std::thread thread;
        bool exiting = false;
    };

    bool EnsureMultithreadProtection();
    bool TryInitializeBackendForSlices(const AlvrSliceConfigC& config);
    bool EnsureSliceRingTextures(ID3D11Texture2D* staging_texture);
    void WorkerLoop(SliceWorker* worker);

    std::shared_ptr<CD3DRender> m_d3dRender;
    AlvrSliceConfigC m_config {};
    uint32_t m_fullWidth = 0;
    uint32_t m_fullHeight = 0;
    DXGI_FORMAT m_ringFormat = DXGI_FORMAT_UNKNOWN;
    bool m_initialized = false;
    bool m_directInputLogged = false;
    uint64_t m_frameIndex = 0;
    uint64_t m_lastKnownBitrateBps = 30'000'000;
    float m_lastKnownFramerate = 90.0f;

    /// Rev #1 fine-grained mutex guarding ONLY microsecond D3D11 submit/map/unmap calls.
    std::mutex m_d3dSubmitMutex;
    SliceIdrState m_idrState;
    SliceBitrateSplitter m_bitrateSplitter;
    std::vector<std::unique_ptr<SliceWorker>> m_workers;
};

#endif // _WIN32

#ifdef __linux__

/// Two-phase double-buffered Vulkan multi-slice encoder pool for Linux (`alvr_server_openvr`).
class LinuxSliceEncoderPool {
public:
    LinuxSliceEncoderPool();
    ~LinuxSliceEncoderPool();

    LinuxSliceEncoderPool(const LinuxSliceEncoderPool&) = delete;
    LinuxSliceEncoderPool& operator=(const LinuxSliceEncoderPool&) = delete;

    bool Initialize(
        alvr::VkContext& vk_ctx,
        const std::string& device_path,
        const alvr::render::Output& source_output,
        const AlvrSliceConfigC& config
    );

    void Shutdown(alvr::VkContext& vk_ctx);

    void SubmitFrame(
        alvr::VkContext& vk_ctx,
        const alvr::render::Output& source_output,
        uint64_t target_timestamp_ns
    );

    void OnStreamStart();
    void InsertIDR();
    void InsertSliceIDR(uint32_t slice_mask);

    uint8_t ActiveSliceCount() const { return m_config.slice_count; }
    bool IsInitialized() const { return m_initialized; }

private:
    struct LinuxSliceWorker;

    alvr::VkContext* m_vkCtx = nullptr;
    AlvrSliceConfigC m_config {};
    bool m_initialized = false;
    uint64_t m_frameIndex = 0;
    uint64_t m_lastKnownBitrateBps = 30'000'000;
    float m_lastKnownFramerate = 90.0f;

    SliceIdrState m_idrState;
    SliceBitrateSplitter m_bitrateSplitter;
    std::vector<std::unique_ptr<LinuxSliceWorker>> m_workers;
};

#endif // __linux__

} // namespace alvr_slice_stream
