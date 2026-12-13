// SPDX-License-Identifier: GPL-3.0-or-later
//
// Adapted from WiVRn (server/encoder/video_encoder.cpp) for alvr-slice-stream.
// Copyright (C) 2022 Guillaume Meunier <guillaume.meunier@centraliens.net>
// Copyright (C) 2022 Patrick Nicolas <patricknicolas@laposte.net>
// Copyright (C) 2026 alvr-slice-stream contributors

#ifdef _WIN32

#include "slice_encoder_pool.hpp"

#include "alvr_server/Logger.h"
#include "alvr_server/Utils.h"
#include "alvr_server/bindings.h"
#include "platform/win32/VideoEncoder.h"
#include "platform/win32/VideoEncoderAMF.h"
#include "platform/win32/VideoEncoderNVENC.h"
#include "platform/win32/VideoEncoderVPL.h"
#ifdef ALVR_GPL
#include "platform/win32/VideoEncoderSW.h"
#endif

#include <algorithm>
#include <d3d10.h>
#include <d3d11_4.h>
#include <string>

namespace alvr_slice_stream {

namespace {

bool IsEvenChromaFormat(DXGI_FORMAT fmt) {
    return fmt == DXGI_FORMAT_NV12 || fmt == DXGI_FORMAT_P010;
}

} // namespace

Win32SliceEncoderPool::Win32SliceEncoderPool() = default;

Win32SliceEncoderPool::~Win32SliceEncoderPool() { Shutdown(); }

bool Win32SliceEncoderPool::EnsureMultithreadProtection() {
    if (!m_d3dRender || !m_d3dRender->GetDevice() || !m_d3dRender->GetContext()) {
        return false;
    }

    bool ok = false;

    Microsoft::WRL::ComPtr<ID3D11Multithread> mt11;
    if (SUCCEEDED(m_d3dRender->GetContext()->QueryInterface(IID_PPV_ARGS(&mt11))) && mt11) {
        mt11->SetMultithreadProtected(TRUE);
        ok = true;
    }

    Microsoft::WRL::ComPtr<ID3D10Multithread> mt10;
    if (SUCCEEDED(m_d3dRender->GetDevice()->QueryInterface(IID_PPV_ARGS(&mt10))) && mt10) {
        mt10->SetMultithreadProtected(TRUE);
        ok = true;
    }

    if (!ok) {
        Warn("[slice-stream] Failed to enable D3D11/D3D10 multithread protection on device.");
    }
    return ok;
}

bool Win32SliceEncoderPool::TryInitializeBackendForSlices(const AlvrSliceConfigC& config) {
    const uint8_t count = config.slice_count;

    auto cleanup_partial = [&](std::vector<std::shared_ptr<VideoEncoder>>& encoders) {
        for (auto& enc : encoders) {
            if (enc) {
                try {
                    enc->Shutdown();
                } catch (...) {
                }
            }
        }
        encoders.clear();
    };

    auto try_backend = [&](const char* backend_name, auto&& factory) -> bool {
        std::vector<std::shared_ptr<VideoEncoder>> encoders;
        encoders.reserve(count);
        try {
            for (uint8_t i = 0; i < count; ++i) {
                const auto& desc = config.slices[i];
                auto enc = factory(desc.encoded_width, desc.encoded_height);
                enc->EnableSliceRingMode(kNumSliceSlots);
                enc->Initialize();
                encoders.push_back(std::move(enc));
            }
        } catch (const Exception& e) {
            Warn(
                "[slice-stream] Backend %s failed for %u slices (possible session/VRAM limit): %s",
                backend_name,
                static_cast<unsigned>(count),
                e.what()
            );
            cleanup_partial(encoders);
            return false;
        } catch (const std::exception& e) {
            Warn(
                "[slice-stream] Backend %s failed for %u slices: %s",
                backend_name,
                static_cast<unsigned>(count),
                e.what()
            );
            cleanup_partial(encoders);
            return false;
        }

        m_workers.clear();
        m_workers.reserve(count);
        for (uint8_t i = 0; i < count; ++i) {
            auto worker = std::make_unique<SliceWorker>();
            worker->slice_id = config.slices[i].slice_id;
            worker->desc = config.slices[i];
            worker->encoder = std::move(encoders[i]);
            m_workers.push_back(std::move(worker));
        }

        Info(
            "[slice-stream] Initialized Win32 multi-encoder pool: backend=%s slices=%u color_space=%u",
            backend_name,
            static_cast<unsigned>(count),
            static_cast<unsigned>(config.color_space)
        );
        return true;
    };

    const auto try_nvenc = [&] {
        return try_backend("NVENC", [&](uint32_t w, uint32_t h) {
            return std::make_shared<VideoEncoderNVENC>(m_d3dRender, static_cast<int>(w), static_cast<int>(h));
        });
    };
    if (Settings_Instance()->m_sdr10bit) {
        return try_nvenc();
    }

#ifdef ALVR_GPL
    if (Settings_Instance()->m_forceSwEncoding) {
        if (try_backend("SW", [&](uint32_t w, uint32_t h) {
                return std::make_shared<VideoEncoderSW>(m_d3dRender, static_cast<int>(w), static_cast<int>(h));
            })) {
            return true;
        }
    }
#endif

    // Match ALVR's stock Win32 hardware probe order: AMF -> NVENC -> VPL -> SW.
    if (try_backend("AMF", [&](uint32_t w, uint32_t h) {
            return std::make_shared<VideoEncoderAMF>(m_d3dRender, static_cast<int>(w), static_cast<int>(h));
        })) {
        return true;
    }

    if (try_nvenc()) {
        return true;
    }

    if (try_backend("VPL", [&](uint32_t w, uint32_t h) {
            return std::make_shared<VideoEncoderVPL>(m_d3dRender, static_cast<int>(w), static_cast<int>(h));
        })) {
        return true;
    }

#ifdef ALVR_GPL
    if (try_backend("SW", [&](uint32_t w, uint32_t h) {
            return std::make_shared<VideoEncoderSW>(m_d3dRender, static_cast<int>(w), static_cast<int>(h));
        })) {
        return true;
    }
#endif

    return false;
}

bool Win32SliceEncoderPool::Initialize(
    std::shared_ptr<CD3DRender> d3d_render,
    const AlvrSliceConfigC& config,
    uint32_t full_width,
    uint32_t full_height
) {
    Shutdown();

    if (!config.enabled || config.slice_count < 2 || config.slice_count > ALVR_SLICE_MAX_COUNT) {
        return false;
    }

    m_d3dRender = std::move(d3d_render);
    m_fullWidth = full_width;
    m_fullHeight = full_height;
    m_config = config;

    if (!EnsureMultithreadProtection()) {
        Warn("[slice-stream] Falling back to stock single-stream encoder (D3D11 multithread unavailable).");
        Shutdown();
        return false;
    }

    if (!TryInitializeBackendForSlices(m_config)) {
        Warn(
            "[slice-stream] Could not allocate %u concurrent hardware encoder sessions; "
            "falling back to stock single-stream encoder.",
            static_cast<unsigned>(m_config.slice_count)
        );
        Shutdown();
        return false;
    }

    m_idrState.Configure(
        m_config.slice_count, Settings_Instance()->m_minimumIdrIntervalMs * 1000ULL
    );
    m_idrState.OnStreamStart();
    m_bitrateSplitter.Configure(m_config);
    m_frameIndex = 0;
    m_lastKnownFramerate = static_cast<float>(std::max(1, Settings_Instance()->m_refreshRate));

    for (auto& worker : m_workers) {
        SliceWorker* raw = worker.get();
        worker->thread = std::thread([this, raw]() { WorkerLoop(raw); });
    }

    m_initialized = true;
    return true;
}

void Win32SliceEncoderPool::Shutdown() {
    for (auto& worker : m_workers) {
        if (!worker) {
            continue;
        }
        {
            std::lock_guard<std::mutex> lock(worker->mutex);
            worker->exiting = true;
        }
        worker->cv.notify_all();
    }

    for (auto& worker : m_workers) {
        if (worker && worker->thread.joinable()) {
            worker->thread.join();
        }
    }

    for (auto& worker : m_workers) {
        if (worker && worker->encoder) {
            try {
                worker->encoder->Shutdown();
            } catch (...) {
            }
            worker->encoder.reset();
        }
    }

    m_workers.clear();
    m_ringFormat = DXGI_FORMAT_UNKNOWN;
    m_initialized = false;
    m_directInputLogged = false;
    m_d3dRender.reset();
}

bool Win32SliceEncoderPool::EnsureSliceRingTextures(ID3D11Texture2D* staging_texture) {
    D3D11_TEXTURE2D_DESC src_desc = {};
    staging_texture->GetDesc(&src_desc);

    if (m_ringFormat == src_desc.Format && !m_workers.empty()
        && m_workers[0]->input_textures[0] != nullptr) {
        return true;
    }

    m_ringFormat = src_desc.Format;
    ID3D11Device* device = m_d3dRender->GetDevice();

    for (auto& worker : m_workers) {
        D3D11_TEXTURE2D_DESC dst_desc = {};
        dst_desc.Width = worker->desc.encoded_width;
        dst_desc.Height = worker->desc.encoded_height;
        dst_desc.MipLevels = 1;
        dst_desc.ArraySize = 1;
        dst_desc.Format = src_desc.Format;
        dst_desc.SampleDesc.Count = 1;
        dst_desc.SampleDesc.Quality = 0;
        dst_desc.Usage = D3D11_USAGE_DEFAULT;
        dst_desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        if (!IsEvenChromaFormat(src_desc.Format)) {
            dst_desc.BindFlags |= D3D11_BIND_RENDER_TARGET;
        }

        // Pre-clear texture memory to zero once at allocation so macroblock right/bottom
        // padding strips never contain uninitialized VRAM garbage.
        for (uint32_t slot = 0; slot < kNumSliceSlots; ++slot) {
            worker->input_textures[slot].Reset();
            HRESULT hr = device->CreateTexture2D(
                &dst_desc, nullptr, worker->input_textures[slot].GetAddressOf()
            );
            if (FAILED(hr)) {
                Error(
                    "[slice-stream] CreateTexture2D failed for slice %u slot %u (%ux%u fmt=%d): 0x%08lx",
                    static_cast<unsigned>(worker->slice_id),
                    slot,
                    dst_desc.Width,
                    dst_desc.Height,
                    static_cast<int>(dst_desc.Format),
                    static_cast<unsigned long>(hr)
                );
                return false;
            }
            if (!IsEvenChromaFormat(src_desc.Format)) {
                Microsoft::WRL::ComPtr<ID3D11RenderTargetView> rtv;
                if (SUCCEEDED(device->CreateRenderTargetView(
                        worker->input_textures[slot].Get(), nullptr, rtv.GetAddressOf()
                    ))) {
                    const float black[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
                    m_d3dRender->GetContext()->ClearRenderTargetView(rtv.Get(), black);
                }
            }
        }
    }

    return true;
}

void Win32SliceEncoderPool::WaitForNextSlotReady() {
    if (!m_initialized) {
        return;
    }
    const uint32_t next_slot = static_cast<uint32_t>(m_frameIndex % kNumSliceSlots);
    for (auto& worker : m_workers) {
        std::unique_lock<std::mutex> lock(worker->mutex);
        worker->cv.wait(lock, [&]() {
            return worker->exiting || worker->slot_state[next_slot] == SlotState::Idle;
        });
    }
}

void Win32SliceEncoderPool::SubmitFrame(
    ID3D11Texture2D* staging_texture, uint64_t presentation_time_us, uint64_t target_timestamp_ns
) {
    if (!m_initialized || !staging_texture) {
        return;
    }

    D3D11_TEXTURE2D_DESC src_desc = {};
    staging_texture->GetDesc(&src_desc);
    const bool chroma_even = IsEvenChromaFormat(src_desc.Format);

    // 1. Poll ALVR's one-shot BitrateManager ONCE centrally per frame.
    const FfiDynamicEncoderParams dyn_params = GetDynamicEncoderParams();
    if (dyn_params.updated) {
        if (dyn_params.bitrate_bps > 0) {
            m_lastKnownBitrateBps = dyn_params.bitrate_bps;
        }
        if (dyn_params.framerate > 0.0f) {
            m_lastKnownFramerate = dyn_params.framerate;
        }
    }

    std::array<uint64_t, ALVR_SLICE_MAX_COUNT> slice_bps {};
    const uint32_t reconfig_mask
        = m_bitrateSplitter.Distribute(m_lastKnownBitrateBps, m_lastKnownFramerate, slice_bps);

    // 2. Poll independent per-slice IDR cooldown mask.
    const uint64_t submit_time_us = GetTimestampUs();
    const uint32_t idr_mask = m_idrState.TakeDueIdrMask(submit_time_us);

    // 3. Select double-buffered ring slot and ensure it is Idle before overwriting.
    const uint32_t slot = static_cast<uint32_t>(m_frameIndex % kNumSliceSlots);

    for (auto& worker : m_workers) {
        std::unique_lock<std::mutex> lock(worker->mutex);
        worker->cv.wait(lock, [&]() {
            return worker->exiting || worker->slot_state[slot] == SlotState::Idle;
        });
        if (worker->exiting) {
            return;
        }
    }

    // 4. Probe direct encoder-owned input surfaces (NVENC zero-double-copy path).
    // Allocate intermediate ring textures only for backends that return nullptr.
    std::array<ID3D11Texture2D*, ALVR_SLICE_MAX_COUNT> direct_targets {};
    bool needs_fallback_ring = false;
    for (size_t i = 0; i < m_workers.size(); ++i) {
        ID3D11Texture2D* direct_tex
            = m_workers[i]->encoder->AcquireDirectSliceInputTexture(slot, src_desc.Format);
        direct_targets[i] = direct_tex;
        if (!direct_tex) {
            needs_fallback_ring = true;
        }
    }
    if (needs_fallback_ring && !EnsureSliceRingTextures(staging_texture)) {
        return;
    }
    const uint64_t frame_index = ++m_frameIndex;
    if (!m_directInputLogged) {
        m_directInputLogged = true;
        if (!needs_fallback_ring) {
            Info(
                "[slice-stream] Engaged zero-double-copy direct slice input (slices=%u, ring_slots=%u)",
                static_cast<unsigned>(m_workers.size()),
                static_cast<unsigned>(kNumSliceSlots)
            );
        }
    }

    // 5. Phase 1 + immediate per-slice wake: extract each slice sub-rect once into either
    // the encoder's registered input texture (direct) or intermediate slot texture, flush,
    // and wake that slice's worker immediately so Slice 0 begins HW encode before Slice 1..N copy.
    ID3D11DeviceContext* ctx = m_d3dRender->GetContext();
    for (size_t i = 0; i < m_workers.size(); ++i) {
        auto& worker = m_workers[i];
        const auto& r = worker->desc.frame_rect;

        uint32_t left = std::min(r.x, src_desc.Width);
        uint32_t top = std::min(r.y, src_desc.Height);
        uint32_t right = std::min(r.x + r.width, src_desc.Width);
        uint32_t bottom = std::min(r.y + r.height, src_desc.Height);
        if (chroma_even) {
            left &= ~1u;
            top &= ~1u;
            right &= ~1u;
            bottom &= ~1u;
        }
        if (right <= left || bottom <= top) {
            continue;
        }

        D3D11_BOX src_box = {};
        src_box.left = left;
        src_box.top = top;
        src_box.front = 0;
        src_box.right = right;
        src_box.bottom = bottom;
        src_box.back = 1;

        ID3D11Texture2D* dst_tex
            = direct_targets[i] ? direct_targets[i] : worker->input_textures[slot].Get();
        {
            std::lock_guard<std::mutex> d3d_lock(m_d3dSubmitMutex);
            ctx->CopySubresourceRegion(dst_tex, 0, 0, 0, 0, staging_texture, 0, &src_box);
            ctx->Flush();
        }

        const uint32_t bit = 1u << static_cast<uint32_t>(i);
        SliceEncodeRequest req {};
        req.slice_id = worker->slice_id;
        req.slice_count = m_config.slice_count;
        req.frame_index = frame_index;
        req.presentation_time_us = presentation_time_us;
        req.target_timestamp_ns = target_timestamp_ns;
        req.submit_time_us = submit_time_us;
        req.insert_idr = (idr_mask & bit) != 0;
        req.reconfigure_bitrate = (reconfig_mask & bit) != 0;
        req.target_bps = slice_bps[i];
        req.framerate = m_lastKnownFramerate;
        req.encoded_width = worker->desc.encoded_width;
        req.encoded_height = worker->desc.encoded_height;
        req.color_space = m_config.color_space;
        req.slot_index = slot;
        req.direct_input_ready = (direct_targets[i] != nullptr);
        req.d3d_submit_mutex = &m_d3dSubmitMutex;

        {
            std::lock_guard<std::mutex> lock(worker->mutex);
            worker->slot_req[slot] = req;
            worker->slot_state[slot] = SlotState::Ready;
        }
        worker->cv.notify_one();
    }
}

void Win32SliceEncoderPool::WorkerLoop(SliceWorker* worker) {
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    Debug(
        "[slice-stream] Win32 slice worker %u started (tid=%lu)",
        static_cast<unsigned>(worker->slice_id),
        static_cast<unsigned long>(GetCurrentThreadId())
    );

    uint32_t next_slot = 0;
    while (true) {
        SliceEncodeRequest req {};
        ID3D11Texture2D* tex = nullptr;
        {
            std::unique_lock<std::mutex> lock(worker->mutex);
            worker->cv.wait(lock, [&]() {
                return worker->exiting || worker->slot_state[next_slot] == SlotState::Ready;
            });
            if (worker->exiting) {
                break;
            }
            worker->slot_state[next_slot] = SlotState::Encoding;
            req = worker->slot_req[next_slot];
            tex = worker->input_textures[next_slot].Get();
        }

        try {
            if (worker->encoder) {
                if (req.direct_input_ready) {
                    worker->encoder->TransmitDirectSliceInput(req);
                } else if (tex) {
                    worker->encoder->TransmitSlice(tex, req);
                }
            }
        } catch (const std::exception& e) {
            Error(
                "[slice-stream] Slice %u encode error: %s",
                static_cast<unsigned>(worker->slice_id),
                e.what()
            );
        }

        {
            std::lock_guard<std::mutex> lock(worker->mutex);
            worker->slot_state[next_slot] = SlotState::Idle;
        }
        worker->cv.notify_all();
        next_slot = (next_slot + 1) % kNumSliceSlots;
    }
}

void Win32SliceEncoderPool::OnStreamStart() {
    m_idrState.OnStreamStart();
    m_bitrateSplitter.Reset();
}

void Win32SliceEncoderPool::InsertIDR() { m_idrState.InsertGlobalIDR(); }

void Win32SliceEncoderPool::InsertSliceIDR(uint32_t slice_mask) {
    m_idrState.InsertSliceIDR(slice_mask);
}

} // namespace alvr_slice_stream

#endif // _WIN32
