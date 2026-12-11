// SPDX-License-Identifier: GPL-3.0-or-later
//
// Adapted from WiVRn (server/encoder/video_encoder.cpp) for alvr-slice-stream.
// Copyright (C) 2022 Guillaume Meunier <guillaume.meunier@centraliens.net>
// Copyright (C) 2022 Patrick Nicolas <patricknicolas@laposte.net>
// Copyright (C) 2026 alvr-slice-stream contributors

#ifdef __linux__

#include "slice_encoder_pool.hpp"

#include "alvr_server/Logger.h"
#include "alvr_server/Utils.h"
#include "alvr_server/bindings.h"
#include "platform/linux/EncodePipeline.h"
#include "platform/linux/Renderer.hpp"
#include "platform/linux/VkContext.hpp"
#include "platform/linux/ffmpeg_helper.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>

namespace alvr_slice_stream {

namespace {

    uint64_t SteadyNowUs() {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                         std::chrono::steady_clock::now().time_since_epoch()
        )
                                         .count());
    }

    uint32_t FindMemoryType(
        alvr::VkContext const& ctx, vk::MemoryPropertyFlags properties, uint32_t type_bits
    ) {
        auto prop = ctx.physDev.getMemoryProperties();
        for (uint32_t i = 0; i < prop.memoryTypeCount; ++i) {
            if ((prop.memoryTypes[i].propertyFlags & properties) == properties
                && (type_bits & (1u << i))) {
                return i;
            }
        }
        throw std::runtime_error("No matching Vulkan device-local memory type for slice image");
    }

    struct SliceVkSurface {
        vk::Image image = VK_NULL_HANDLE;
        vk::DeviceMemory memory = VK_NULL_HANDLE;
        VkImageCreateInfo image_ci { };
        VkDeviceSize alloc_size = 0;
        alvr::DrmImage drm { };
        std::unique_ptr<alvr::VkFrame> frame;

        void Destroy(alvr::VkContext& ctx) {
            frame.reset();
            if (drm.fd >= 0) {
                close(drm.fd);
                drm.fd = -1;
            }
            if (image) {
                ctx.dev.destroy(image);
                image = VK_NULL_HANDLE;
            }
            if (memory) {
                ctx.dev.free(memory);
                memory = VK_NULL_HANDLE;
            }
        }
    };

    SliceVkSurface CreateSliceSurface(
        alvr::VkContext& ctx,
        const alvr::render::Output& source_output,
        uint32_t encoded_w,
        uint32_t encoded_h
    ) {
        SliceVkSurface surf { };
        const bool use_opaque_fd = (ctx.meta.vendor == alvr::Vendor::Nvidia);

        vk::ImageCreateInfo img_ci {
            .imageType = vk::ImageType::e2D,
            .format = static_cast<vk::Format>(source_output.imageCI.format),
            .extent = { encoded_w, encoded_h, 1 },
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = vk::SampleCountFlagBits::e1,
            .tiling = use_opaque_fd ? vk::ImageTiling::eOptimal : vk::ImageTiling::eLinear,
            .usage = vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eTransferSrc
                | vk::ImageUsageFlagBits::eSampled,
            .sharingMode = vk::SharingMode::eExclusive,
            .initialLayout = vk::ImageLayout::eUndefined,
        };

        vk::ExternalMemoryImageCreateInfo ext_ci {
            .handleTypes = use_opaque_fd ? vk::ExternalMemoryHandleTypeFlagBits::eOpaqueFd
                                         : vk::ExternalMemoryHandleTypeFlagBits::eDmaBufEXT,
        };
        img_ci.pNext = &ext_ci;

        surf.image = ctx.dev.createImage(img_ci);
        surf.image_ci = static_cast<VkImageCreateInfo>(img_ci);
        surf.image_ci.pNext = nullptr;

        auto mem_reqs = ctx.dev.getImageMemoryRequirements(surf.image);
        surf.alloc_size = mem_reqs.size;

        vk::ExportMemoryAllocateInfo export_info {
            .handleTypes = ext_ci.handleTypes,
        };
        vk::MemoryDedicatedAllocateInfo dedicated_info {
            .pNext = &export_info,
            .image = surf.image,
        };
        vk::MemoryAllocateInfo alloc_info {
            .pNext = &dedicated_info,
            .allocationSize = mem_reqs.size,
            .memoryTypeIndex = FindMemoryType(
                ctx, vk::MemoryPropertyFlagBits::eDeviceLocal, mem_reqs.memoryTypeBits
            ),
        };
        surf.memory = ctx.dev.allocateMemory(alloc_info);
        ctx.dev.bindImageMemory(surf.image, surf.memory, 0);

        if (!use_opaque_fd) {
            vk::MemoryGetFdInfoKHR fd_info {
                .memory = surf.memory,
                .handleType = vk::ExternalMemoryHandleTypeFlagBits::eDmaBufEXT,
            };
            surf.drm.fd = ctx.dev.getMemoryFdKHR(fd_info, ctx.dispatch);
            surf.drm.format = source_output.drm.format;
            surf.drm.modifier = 0; // DRM_FORMAT_MOD_LINEAR
            surf.drm.planes = 1;
            auto sub_layout = ctx.dev.getImageSubresourceLayout(
                surf.image, vk::ImageSubresource { vk::ImageAspectFlagBits::eColor, 0, 0 }
            );
            surf.drm.strides[0] = static_cast<uint32_t>(sub_layout.rowPitch);
            surf.drm.offsets[0] = static_cast<uint32_t>(sub_layout.offset);
        }

        surf.frame = std::make_unique<alvr::VkFrame>(
            ctx, surf.image, surf.image_ci, surf.alloc_size, surf.memory, surf.drm
        );
        return surf;
    }

} // namespace

struct LinuxSliceEncoderPool::LinuxSliceWorker {
    // Single-slot mailbox: one actual input in-flight per slice. The dispatch
    // thread blocks until the worker drains the current slot before starting
    // the next copy.
    static constexpr uint32_t kSlots = 1;

    enum class SlotState : uint8_t { Idle = 0, Ready = 1, Encoding = 2 };

    uint8_t slice_id = 0;
    AlvrSliceDescriptorC desc { };
    SliceVkSurface surface { };
    std::unique_ptr<alvr::EncodePipeline> pipeline;
    vk::CommandPool cmd_pool = VK_NULL_HANDLE;
    vk::CommandBuffer cmd_buf[kSlots] { };
    vk::Fence copy_fence[kSlots] { };
    SlotState slot_state[kSlots] = { SlotState::Idle };
    SliceEncodeRequest slot_req[kSlots] { };
    std::mutex mutex;
    std::condition_variable cv;
    std::thread thread;
    bool exiting = false;
};

LinuxSliceEncoderPool::LinuxSliceEncoderPool() = default;

LinuxSliceEncoderPool::~LinuxSliceEncoderPool() {
    if (m_vkCtx && m_initialized) {
        Shutdown(*m_vkCtx);
    }
}

bool LinuxSliceEncoderPool::Initialize(
    alvr::VkContext& vk_ctx,
    const std::string& device_path,
    const alvr::render::Output& source_output,
    const AlvrSliceConfigC& config
) {
    if (m_initialized && m_vkCtx) {
        Shutdown(*m_vkCtx);
    }

    if (!config.enabled || config.slice_count < 2 || config.slice_count > ALVR_SLICE_MAX_COUNT) {
        return false;
    }

    m_vkCtx = &vk_ctx;
    m_config = config;

    try {
        m_workers.reserve(config.slice_count);
        for (uint8_t i = 0; i < config.slice_count; ++i) {
            auto worker = std::make_unique<LinuxSliceWorker>();
            worker->slice_id = config.slices[i].slice_id;
            worker->desc = config.slices[i];

            worker->surface = CreateSliceSurface(
                vk_ctx, source_output, worker->desc.encoded_width, worker->desc.encoded_height
            );
            worker->pipeline = alvr::EncodePipeline::Create(
                vk_ctx,
                device_path,
                *worker->surface.frame,
                worker->desc.encoded_width,
                worker->desc.encoded_height
            );
            if (!worker->pipeline) {
                throw std::runtime_error("EncodePipeline::Create returned null for slice");
            }

            vk::CommandPoolCreateInfo pool_ci {
                .flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer
                    | vk::CommandPoolCreateFlagBits::eTransient,
                .queueFamilyIndex = vk_ctx.meta.queueFamily,
            };
            worker->cmd_pool = vk_ctx.dev.createCommandPool(pool_ci);

            vk::CommandBufferAllocateInfo alloc_ci {
                .commandPool = worker->cmd_pool,
                .level = vk::CommandBufferLevel::ePrimary,
                .commandBufferCount = LinuxSliceWorker::kSlots,
            };
            auto bufs = vk_ctx.dev.allocateCommandBuffers(alloc_ci);
            for (uint32_t s = 0; s < LinuxSliceWorker::kSlots; ++s) {
                worker->cmd_buf[s] = bufs[s];
                worker->copy_fence[s] = vk_ctx.dev.createFence(
                    vk::FenceCreateInfo { .flags = vk::FenceCreateFlagBits::eSignaled }
                );
            }

            m_workers.push_back(std::move(worker));
        }
    } catch (const std::exception& e) {
        Warn(
            "[slice-stream] Linux multi-encoder pool init failed for %u slices (%s); aborting "
            "negotiation.",
            static_cast<unsigned>(config.slice_count),
            e.what()
        );
        Shutdown(vk_ctx);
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
        LinuxSliceWorker* raw = worker.get();
        worker->thread = std::thread([this, raw]() {
            SliceEncodeStamps stamps;
            while (true) {
                SliceEncodeRequest req { };
                {
                    std::unique_lock<std::mutex> lock(raw->mutex);
                    raw->cv.wait(lock, [&]() {
                        return raw->exiting
                            || raw->slot_state[0] == LinuxSliceWorker::SlotState::Ready;
                    });
                    if (raw->exiting) {
                        break;
                    }
                    raw->slot_state[0] = LinuxSliceWorker::SlotState::Encoding;
                    req = raw->slot_req[0];
                }

                try {
                    // The copy fence MUST gate reads: if it times out or fails,
                    // the surface does not contain valid pixels and we must not
                    // hand it to the encoder.
                    auto fence_result
                        = m_vkCtx->dev.waitForFences(raw->copy_fence[0], VK_TRUE, 1'000'000'000ULL);
                    if (fence_result != vk::Result::eSuccess) {
                        Error(
                            "[slice-stream] copy fence wait failed (%d)",
                            static_cast<int>(fence_result)
                        );
                        ReportSliceEncoderFailure();
                        std::lock_guard<std::mutex> lock(raw->mutex);
                        raw->exiting = true;
                        raw->cv.notify_all();
                        return;
                    }
                    if (req.reconfigure_bitrate) {
                        FfiDynamicEncoderParams slice_params { };
                        slice_params.updated = 1;
                        slice_params.bitrate_bps = req.target_bps;
                        slice_params.framerate = req.framerate;
                        raw->pipeline->SetParams(slice_params);
                    }
                    raw->pipeline->PushFrame(req.frame_index, req.insert_idr);
                    stamps.Store(req);
                    alvr::FramePacket pkt { };
                    if (raw->pipeline->GetEncoded(pkt)) {
                        const auto* stamp = stamps.Find(pkt.pts);
                        if (!stamp) {
                            throw std::runtime_error("encoded slice has no matching frame index");
                        }
                        const uint64_t done_us = SteadyNowUs();
                        const uint32_t offset_us = (done_us >= stamp->submit_time_us)
                            ? static_cast<uint32_t>(done_us - stamp->submit_time_us)
                            : 0u;
                        ParseSliceFrameNals(
                            req.slice_id,
                            req.slice_count,
                            stamp->frame_index,
                            req.encoded_width,
                            req.encoded_height,
                            raw->pipeline->GetCodec(),
                            pkt.data,
                            pkt.size,
                            stamp->target_timestamp_ns,
                            pkt.isIDR,
                            offset_us
                        );
                    }
                } catch (const std::exception& e) {
                    Error(
                        "[slice-stream] Linux slice %u encode error: %s",
                        static_cast<unsigned>(raw->slice_id),
                        e.what()
                    );
                }

                {
                    std::lock_guard<std::mutex> lock(raw->mutex);
                    raw->slot_state[0] = LinuxSliceWorker::SlotState::Idle;
                }
                raw->cv.notify_all();
            }
        });
    }

    Info(
        "[slice-stream] Initialized Linux multi-encoder pool: slices=%u color_space=%u",
        static_cast<unsigned>(m_config.slice_count),
        static_cast<unsigned>(m_config.color_space)
    );
    m_initialized = true;
    return true;
}

void LinuxSliceEncoderPool::Shutdown(alvr::VkContext& vk_ctx) {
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

    vk_ctx.dev.waitIdle();

    for (auto& worker : m_workers) {
        if (!worker) {
            continue;
        }
        worker->pipeline.reset();
        worker->surface.Destroy(vk_ctx);
        for (uint32_t s = 0; s < LinuxSliceWorker::kSlots; ++s) {
            if (worker->copy_fence[s]) {
                vk_ctx.dev.destroy(worker->copy_fence[s]);
                worker->copy_fence[s] = VK_NULL_HANDLE;
            }
        }
        if (worker->cmd_pool) {
            vk_ctx.dev.destroy(worker->cmd_pool);
            worker->cmd_pool = VK_NULL_HANDLE;
        }
    }

    m_workers.clear();
    m_initialized = false;
    m_vkCtx = nullptr;
}

void LinuxSliceEncoderPool::SubmitFrame(
    alvr::VkContext& vk_ctx, const alvr::render::Output& source_output, uint64_t target_timestamp_ns
) {
    if (!m_initialized) {
        return;
    }

    const FfiDynamicEncoderParams dyn_params = GetDynamicEncoderParams();
    if (dyn_params.updated) {
        if (dyn_params.bitrate_bps > 0) {
            m_lastKnownBitrateBps = dyn_params.bitrate_bps;
        }
        if (dyn_params.framerate > 0.0f) {
            m_lastKnownFramerate = dyn_params.framerate;
        }
    }

    std::array<uint64_t, ALVR_SLICE_MAX_COUNT> slice_bps { };
    const uint32_t reconfig_mask
        = m_bitrateSplitter.Distribute(m_lastKnownBitrateBps, m_lastKnownFramerate, slice_bps);
    const uint64_t submit_time_us = SteadyNowUs();
    const uint32_t idr_mask = m_idrState.TakeDueIdrMask(submit_time_us);

    const uint64_t frame_index = ++m_frameIndex;
    // Single-slot mailbox: always copy into slot 0. The dispatch thread
    // blocks on slot 0 being Idle (worker drained) before starting the next copy.
    constexpr uint32_t slot = 0;

    for (size_t i = 0; i < m_workers.size(); ++i) {
        auto& worker = m_workers[i];
        {
            std::unique_lock<std::mutex> lock(worker->mutex);
            worker->cv.wait(lock, [&]() {
                return worker->exiting
                    || worker->slot_state[slot] == LinuxSliceWorker::SlotState::Idle;
            });
            if (worker->exiting) {
                return;
            }
        }

        auto cmd = worker->cmd_buf[slot];
        cmd.reset();
        cmd.begin(
            vk::CommandBufferBeginInfo { .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit }
        );

        vk::ImageMemoryBarrier to_dst {
            .srcAccessMask = vk::AccessFlagBits::eNone,
            .dstAccessMask = vk::AccessFlagBits::eTransferWrite,
            .oldLayout = vk::ImageLayout::eUndefined,
            .newLayout = vk::ImageLayout::eTransferDstOptimal,
            .image = worker->surface.image,
            .subresourceRange = { vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1 },
        };
        cmd.pipelineBarrier(
            vk::PipelineStageFlagBits::eTopOfPipe,
            vk::PipelineStageFlagBits::eTransfer,
            { },
            { },
            { },
            to_dst
        );

        const auto& r = worker->desc.frame_rect;
        vk::ImageCopy copy_region {
            .srcSubresource = { vk::ImageAspectFlagBits::eColor, 0, 0, 1 },
            .srcOffset = { static_cast<int32_t>(r.x), static_cast<int32_t>(r.y), 0 },
            .dstSubresource = { vk::ImageAspectFlagBits::eColor, 0, 0, 1 },
            .dstOffset = { 0, 0, 0 },
            .extent = { r.width, r.height, 1 },
        };
        cmd.copyImage(
            source_output.image.image,
            vk::ImageLayout::eGeneral,
            worker->surface.image,
            vk::ImageLayout::eTransferDstOptimal,
            copy_region
        );

        vk::ImageMemoryBarrier to_general {
            .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
            .dstAccessMask = vk::AccessFlagBits::eMemoryRead,
            .oldLayout = vk::ImageLayout::eTransferDstOptimal,
            .newLayout = vk::ImageLayout::eGeneral,
            .image = worker->surface.image,
            .subresourceRange = { vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1 },
        };
        cmd.pipelineBarrier(
            vk::PipelineStageFlagBits::eTransfer,
            vk::PipelineStageFlagBits::eBottomOfPipe,
            { },
            { },
            { },
            to_general
        );
        cmd.end();

        vk_ctx.dev.resetFences(worker->copy_fence[slot]);
        vk::SubmitInfo submit {
            .commandBufferCount = 1,
            .pCommandBuffers = &cmd,
        };
        vk_ctx.useQueue([&](vk::Queue& q) { q.submit(submit, worker->copy_fence[slot]); });

        const uint32_t bit = 1u << static_cast<uint32_t>(i);
        SliceEncodeRequest req { };
        req.slice_id = worker->slice_id;
        req.slice_count = m_config.slice_count;
        req.frame_index = frame_index;
        req.target_timestamp_ns = target_timestamp_ns;
        req.submit_time_us = submit_time_us;
        req.insert_idr = (idr_mask & bit) != 0;
        req.reconfigure_bitrate = (reconfig_mask & bit) != 0;
        req.target_bps = slice_bps[i];
        req.framerate = m_lastKnownFramerate;
        req.encoded_width = worker->desc.encoded_width;
        req.encoded_height = worker->desc.encoded_height;
        req.color_space = m_config.color_space;

        {
            std::lock_guard<std::mutex> lock(worker->mutex);
            worker->slot_req[slot] = req;
            worker->slot_state[slot] = LinuxSliceWorker::SlotState::Ready;
        }
        worker->cv.notify_one();
    }
}

void LinuxSliceEncoderPool::OnStreamStart() {
    m_idrState.OnStreamStart();
    m_bitrateSplitter.Reset();
}

void LinuxSliceEncoderPool::InsertIDR() { m_idrState.InsertGlobalIDR(); }

void LinuxSliceEncoderPool::InsertSliceIDR(uint32_t slice_mask) {
    m_idrState.InsertSliceIDR(slice_mask);
}

} // namespace alvr_slice_stream

#endif // __linux__
