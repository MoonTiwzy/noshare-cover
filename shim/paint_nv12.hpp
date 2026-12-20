// Direct GLES 3.00 NV12 (R8 + RG8) cover renderer, GL_EXT_memory_object_fd OPAQUE_FD
// interop, and GLsync token retirement. Used by paint_media.cpp / paint.cpp for CPU NV12,
// 2-plane GPU DMA-BUF NV12, and 2-plane OPAQUE_FD NV12 video covers on RT_GL, and by
// main.cpp / config.cpp to advertise GLES NV12 support, DMA-BUF modifiers, and GL UUIDs.

#pragma once

#include "shim.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#pragma GCC visibility push(hidden)
namespace nsc::nv12 {

    struct SGlUuids {
        std::array<uint8_t, 16>              driver{};
        std::vector<std::array<uint8_t, 16>> devices;
        bool                                 valid = false;
    };

    bool                  supported();
    std::vector<uint64_t> queryDmaBufModifiers();
    SGlUuids              queryGlUuids();
    bool                  uploadCpu(uint64_t coverId, const nsc_frame& f);
    bool                  importDmaBuf(uint64_t coverId, const nsc_frame& f);
    bool                  importOpaqueFd(uint64_t coverId, const nsc_frame& f);
    bool                  drawCover(Render::CRenderContext& ctx, uint64_t coverId, const CBox& box, const CRegion& clip, float rounding, float roundingPower, float alpha,
                                    bool isDmaBuf, uint64_t bufferId);
    void                  evictBufferIds(const uint64_t* ids, size_t count);
    void                  evictCover(uint64_t coverId);
    void                  releaseAll();
    bool                  hasPendingTokens();
    void                  fenceDmaBufUse(uint64_t coverId, uint64_t token);
    void                  pollCompletedTokens(void (*releaseFn)(uint64_t coverId, uint64_t token));

} // namespace nsc::nv12
#pragma GCC visibility pop
