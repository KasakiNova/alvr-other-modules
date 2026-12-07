// SPDX-License-Identifier: GPL-3.0-or-later
//
// Adapted from WiVRn (server/encoder/idr_handler.cpp) for alvr-slice-stream.
// Copyright (C) 2025 Patrick Nicolas <patricknicolas@laposte.net>
// Copyright (C) 2026 alvr-slice-stream contributors

#include "slice_encoder_pool.hpp"

#include <algorithm>
#include <cmath>

namespace alvr_slice_stream {

namespace {

uint32_t ComputeActiveMask(uint8_t slice_count) {
    if (slice_count == 0) {
        return 0;
    }
    if (slice_count >= ALVR_SLICE_MAX_COUNT) {
        return (1u << ALVR_SLICE_MAX_COUNT) - 1u;
    }
    return (1u << slice_count) - 1u;
}

} // namespace

SliceIdrState::SliceIdrState() = default;

void SliceIdrState::Configure(uint8_t slice_count, uint64_t min_idr_interval_us) {
    std::lock_guard<std::mutex> lock(m_mutex);
    m_sliceCount = std::clamp<uint8_t>(slice_count, 1, ALVR_SLICE_MAX_COUNT);
    m_minIdrIntervalUs = min_idr_interval_us;
}

void SliceIdrState::OnStreamStart() {
    std::lock_guard<std::mutex> lock(m_mutex);
    for (uint8_t i = 0; i < ALVR_SLICE_MAX_COUNT; ++i) {
        m_slots[i].pending = (i < m_sliceCount);
        m_slots[i].has_sent = false;
        m_slots[i].last_idr_us = 0;
    }
}

void SliceIdrState::InsertSliceIDR(uint32_t slice_mask) {
    std::lock_guard<std::mutex> lock(m_mutex);
    const uint32_t active = ComputeActiveMask(m_sliceCount);
    const uint32_t effective = slice_mask & active;
    for (uint8_t i = 0; i < m_sliceCount; ++i) {
        if ((effective & (1u << i)) != 0) {
            m_slots[i].pending = true;
        }
    }
}

void SliceIdrState::InsertGlobalIDR() { InsertSliceIDR(UINT32_MAX); }

uint32_t SliceIdrState::TakeDueIdrMask(uint64_t now_us) {
    std::lock_guard<std::mutex> lock(m_mutex);
    uint32_t due_mask = 0;
    for (uint8_t i = 0; i < m_sliceCount; ++i) {
        auto& slot = m_slots[i];
        if (!slot.pending) {
            continue;
        }
        const bool cooldown_ok = !slot.has_sent
            || (now_us >= slot.last_idr_us && (now_us - slot.last_idr_us) >= m_minIdrIntervalUs);
        if (cooldown_ok) {
            due_mask |= (1u << i);
            slot.pending = false;
            slot.has_sent = true;
            slot.last_idr_us = now_us;
        }
    }
    return due_mask;
}

uint32_t SliceIdrState::ActiveMask() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return ComputeActiveMask(m_sliceCount);
}

void SliceBitrateSplitter::Configure(const AlvrSliceConfigC& config) {
    m_sliceCount = std::min<uint8_t>(config.slice_count, ALVR_SLICE_MAX_COUNT);
    m_areaWeights.fill(0.0);
    m_activeBps.fill(0);
    m_hasFramerate = false;
    m_lastFramerate = 0.0f;

    if (m_sliceCount == 0) {
        return;
    }

    // Strictly post-FFR pixel-area weighting (Revision #5c: no extra foveation multiplier).
    double total_area = 0.0;
    for (uint8_t i = 0; i < m_sliceCount; ++i) {
        const auto& r = config.slices[i].frame_rect;
        const double area = static_cast<double>(r.width) * static_cast<double>(r.height);
        m_areaWeights[i] = area;
        total_area += area;
    }

    if (total_area > 0.0) {
        for (uint8_t i = 0; i < m_sliceCount; ++i) {
            m_areaWeights[i] /= total_area;
        }
    } else {
        const double uniform = 1.0 / static_cast<double>(m_sliceCount);
        for (uint8_t i = 0; i < m_sliceCount; ++i) {
            m_areaWeights[i] = uniform;
        }
    }
}

void SliceBitrateSplitter::Reset() {
    m_activeBps.fill(0);
    m_hasFramerate = false;
    m_lastFramerate = 0.0f;
}

uint32_t SliceBitrateSplitter::Distribute(
    uint64_t total_bps,
    float framerate,
    std::array<uint64_t, ALVR_SLICE_MAX_COUNT>& out_bps
) {
    out_bps.fill(0);
    if (m_sliceCount == 0) {
        return 0;
    }

    const bool valid_fps = std::isfinite(framerate) && framerate > 0.0f;
    const bool fps_changed
        = !m_hasFramerate || (valid_fps && std::fabs(framerate - m_lastFramerate) > 0.01f);
    if (valid_fps) {
        m_lastFramerate = framerate;
        m_hasFramerate = true;
    }

    uint32_t reconfig_mask = 0;
    for (uint8_t i = 0; i < m_sliceCount; ++i) {
        const double raw = std::round(static_cast<double>(total_bps) * m_areaWeights[i]);
        const uint64_t target = std::max<uint64_t>(
            kMinSliceBitrateBps, raw > 0.0 ? static_cast<uint64_t>(raw) : 0ULL
        );
        out_bps[i] = target;

        const uint64_t prev = m_activeBps[i];
        bool crossed = (prev == 0);
        if (!crossed) {
            const uint64_t diff = (target > prev) ? (target - prev) : (prev - target);
            crossed = (static_cast<double>(diff) / static_cast<double>(prev))
                > kBitrateHysteresisRatio;
        }
        if (fps_changed || crossed) {
            m_activeBps[i] = target;
            reconfig_mask |= (1u << i);
        }
    }
    return reconfig_mask;
}

} // namespace alvr_slice_stream
