// Texture cache, direct NV12 (CPU / DMA-BUF / OPAQUE_FD) media drawing, 2-FBO ping-pong
// blur/pixelate effects, and quantized bent-window rendering.
// Kept free of std::format / CHyprBorderDecoration so parallel C++ builds stay fast.

#include "shim.hpp"
#include "paint_nv12.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <drm_fourcc.h>
#include <ranges>
#include <utility>
#include <vector>

#include "Compositor.hpp"
#include "desktop/view/window/WindowEffectsController.hpp"
#include "render/OpenGL.hpp"
#include "render/Renderer.hpp"
#include "render/transformer/TransformerList.hpp"

#include <aquamarine/buffer/Buffer.hpp>
#include <hyprutils/utils/ScopeGuard.hpp>

namespace nsc {

    namespace {

        // 6-slot LRU per cover (>= MAX_OUT = 5 in gpu-helper OutputRing) so a 5-buffer ring
        // never thrashes on 60 fps bursts; destroyed buffer_ids are still evicted eagerly.
        constexpr size_t  MAX_BUFFER_TEXTURES        = 6;
        constexpr uint8_t TRANSIENT_CPU_FALLBACK_MAX = 8;
        constexpr int     MAX_GL_ERR_DRAIN           = 16;
        constexpr auto    PRUNE_EVERY                = std::chrono::seconds(2);
        constexpr auto    SPARE_SLOT_TTL             = std::chrono::seconds(5);
        constexpr auto    NV12_SUSPEND_TTL           = std::chrono::seconds(1);

        bool glSyncAvailable() {
            if (!g_pCompositor || g_pCompositor->m_isShuttingDown)
                return false;
            if (!g_pHyprRenderer || g_pHyprRenderer->type() != Render::IHyprRenderer::RT_GL)
                return false;
            const auto* gl = Render::GL::g_pHyprOpenGL.get();
            if (!gl || gl->m_eglDisplay == EGL_NO_DISPLAY || gl->m_eglContext == EGL_NO_CONTEXT)
                return false;
            return gl->m_eglContextVersion >= Render::GL::CHyprOpenGLImpl::EGL_CONTEXT_GLES_3_0;
        }

        bool ensureGLCurrent() {
            if (!glSyncAvailable())
                return false;
            auto* gl = Render::GL::g_pHyprOpenGL.get();
            if (eglGetCurrentContext() != gl->m_eglContext)
                gl->makeEGLCurrent();
            return eglGetCurrentContext() == gl->m_eglContext;
        }

        void deleteSyncSafe(GLsync& sync) {
            if (!sync)
                return;
            if (ensureGLCurrent())
                glDeleteSync(sync);
            sync = nullptr;
        }

        struct SBufferTex {
            uint64_t             id = 0;
            SP<Render::ITexture> tex;
        };

        // Texture cache keyed by cover id. Cleared entirely when the core epoch changes.
        struct SCachedTexture {
            SP<Render::ITexture>                  tex;
            // Adaptive 1-slot + non-blocking GLsync for CPU BGRA8 updates: slot 0 is updated
            // in-place once GLsync signals (cutting CPU BGRA VRAM by 50%); slot 1 is allocated
            // lazily only when a new upload arrives while the GPU is still reading slot 0, and
            // reclaimed after 5s of single-slot steady state.
            std::array<SP<Render::ITexture>, 2>   cpuSlots;
            uint8_t                               cpuSlot        = 0;
            GLsync                                cpuDrawSync    = nullptr;
            std::chrono::steady_clock::time_point cpuSlot1UsedAt{};
            uint64_t                              generation     = 0;
            uint64_t                              bufferId       = 0;
            uint64_t                              modifier       = 0;
            uint32_t                              w = 0, h = 0;
            uint32_t                              fourcc    = 0;
            uint32_t                              frameKind = NSC_FRAME_NONE;
            bool                                  dmabuf           = false;
            bool                                  nv12             = false;
            bool                                  nv12GpuSuspended = false;
            uint8_t                               cpuFallbackRun   = 0;
            std::chrono::steady_clock::time_point nv12SuspendedAt{};
            // Frames in video memory: the decoder puts them into a few buffers in turn, and a
            // texture imported from a buffer shows whatever was last decoded into it. So each
            // buffer is imported once (by its id) and a new frame only picks its texture.
            // Ordered from least-recently-used (front) to most-recently-used (back).
            std::vector<SBufferTex>               buffers;

            SCachedTexture() = default;
            ~SCachedTexture() {
                deleteSyncSafe(cpuDrawSync);
            }
            SCachedTexture(const SCachedTexture&)            = delete;
            SCachedTexture& operator=(const SCachedTexture&) = delete;
            SCachedTexture(SCachedTexture&& o) noexcept
                : tex(std::move(o.tex)), cpuSlots(std::move(o.cpuSlots)), cpuSlot(o.cpuSlot), cpuDrawSync(std::exchange(o.cpuDrawSync, nullptr)),
                  cpuSlot1UsedAt(o.cpuSlot1UsedAt), generation(o.generation), bufferId(o.bufferId), modifier(o.modifier), w(o.w), h(o.h), fourcc(o.fourcc),
                  frameKind(o.frameKind), dmabuf(o.dmabuf), nv12(o.nv12), nv12GpuSuspended(o.nv12GpuSuspended), cpuFallbackRun(o.cpuFallbackRun),
                  nv12SuspendedAt(o.nv12SuspendedAt), buffers(std::move(o.buffers)) {}
            SCachedTexture& operator=(SCachedTexture&& o) noexcept {
                if (this == &o)
                    return *this;
                deleteSyncSafe(cpuDrawSync);
                tex              = std::move(o.tex);
                cpuSlots         = std::move(o.cpuSlots);
                cpuSlot          = o.cpuSlot;
                cpuDrawSync      = std::exchange(o.cpuDrawSync, nullptr);
                cpuSlot1UsedAt   = o.cpuSlot1UsedAt;
                generation       = o.generation;
                bufferId         = o.bufferId;
                modifier         = o.modifier;
                w                = o.w;
                h                = o.h;
                fourcc           = o.fourcc;
                frameKind        = o.frameKind;
                dmabuf           = o.dmabuf;
                nv12             = o.nv12;
                nv12GpuSuspended = o.nv12GpuSuspended;
                cpuFallbackRun   = o.cpuFallbackRun;
                nv12SuspendedAt  = o.nv12SuspendedAt;
                buffers          = std::move(o.buffers);
                return *this;
            }
        };

        std::unordered_map<uint64_t, SCachedTexture> g_textures;
        uint64_t                                     g_epoch = 0;
        std::chrono::steady_clock::time_point        g_lastPrune{};

        bool isOpaqueFourcc(uint32_t fourcc) {
            return fourcc == DRM_FORMAT_XRGB8888 || fourcc == DRM_FORMAT_XBGR8888 || fourcc == DRM_FORMAT_NV12;
        }

        void onDmaBufTokenCompleted(uint64_t coverId, uint64_t token) {
            nsc_release_deferred(coverId, token);
        }

        void fenceDmaBufIfNeeded(uint64_t coverId) {
            if (!nsc::nv12::supported())
                return;
            if (const uint64_t tok = nsc_defer_dmabuf_release(coverId))
                nsc::nv12::fenceDmaBufUse(coverId, tok);
        }

        // Core frame -> Hyprland texture (non-NV12 RGB path). A new texture only when the frame changed.
        SP<Render::ITexture> textureFor(const nsc_frame& f) {
            syncEpoch();
            if (f.width == 0 || f.height == 0)
                return nullptr;

            auto& c = g_textures[f.cover_id];
            if (c.nv12) {
                // Keep cached GPU NV12 (OPAQUE_FD / DMA-BUF) imports intact across transient
                // CPU fallback frames (e.g. OutputRing RingFull spills) so resuming NV12 hits
                // cache without re-importing every buffer; drainEvictedBuffers() still drops
                // destroyed decoder buffers eagerly and pruneTexturesNow() expires static
                // fallbacks after NV12_SUSPEND_TTL.
                if (!c.dmabuf || f.kind != NSC_FRAME_CPU) {
                    nsc::nv12::evictCover(f.cover_id);
                    c.nv12GpuSuspended = false;
                    c.cpuFallbackRun   = 0;
                    c.nv12SuspendedAt  = {};
                } else {
                    c.nv12GpuSuspended = true;
                    c.cpuFallbackRun   = 0;
                    c.nv12SuspendedAt  = std::chrono::steady_clock::now();
                }
                c.nv12       = false;
                c.generation = 0;
            }
            const bool wantDmaBuf = (f.kind == NSC_FRAME_DMABUF);
            if (c.tex && c.tex->ok() && c.dmabuf == wantDmaBuf && c.frameKind == f.kind && c.generation == f.generation && c.w == f.width && c.h == f.height &&
                c.fourcc == f.fourcc && (!wantDmaBuf || (c.modifier == f.modifier && c.bufferId == f.buffer_id)))
                return c.tex;

            if (c.nv12GpuSuspended) {
                if (f.kind != NSC_FRAME_CPU || ++c.cpuFallbackRun >= TRANSIENT_CPU_FALLBACK_MAX) {
                    nsc::nv12::evictCover(f.cover_id);
                    c.nv12GpuSuspended = false;
                    c.cpuFallbackRun   = 0;
                    c.nv12SuspendedAt  = {};
                }
            }

            const bool opaque = isOpaqueFourcc(f.fourcc);
            if (f.kind == NSC_FRAME_CPU && f.pixels && f.stride > 0) {
                c.buffers.clear();
                auto* const    px         = const_cast<uint8_t*>(f.pixels);
                const Vector2D size{double(f.width), double(f.height)};
                const bool     sameLayout = !c.dmabuf && c.w == f.width && c.h == f.height && c.fourcc == f.fourcc;
                if (!sameLayout) {
                    // Release old GPU textures before allocating the new size to avoid 2x resize spikes.
                    deleteSyncSafe(c.cpuDrawSync);
                    c.tex.reset();
                    c.cpuSlots       = {};
                    c.cpuSlot        = 0;
                    c.cpuSlot1UsedAt = {};
                    c.cpuSlots[0]    = g_pHyprRenderer->createTexture(f.fourcc, px, f.stride, size, false, opaque);
                    c.tex            = c.cpuSlots[0];
                } else {
                    const auto now = std::chrono::steady_clock::now();
                    if (ensureGLCurrent()) {
                        bool prevDone = true;
                        if (c.cpuDrawSync) {
                            const GLenum wait = glClientWaitSync(c.cpuDrawSync, 0, 0);
                            if (wait == GL_ALREADY_SIGNALED || wait == GL_CONDITION_SATISFIED || wait == GL_WAIT_FAILED) {
                                glDeleteSync(c.cpuDrawSync);
                                c.cpuDrawSync = nullptr;
                            } else {
                                prevDone = false;
                            }
                        }
                        if (prevDone) {
                            // Previous GPU draw finished: update slot 0 in-place (-50% CPU BGRA VRAM).
                            c.cpuSlot = 0;
                            if (c.cpuSlots[1] && c.cpuSlot1UsedAt != std::chrono::steady_clock::time_point{} && now - c.cpuSlot1UsedAt >= SPARE_SLOT_TTL) {
                                c.cpuSlots[1].reset();
                                c.cpuSlot1UsedAt = {};
                            }
                        } else {
                            // GPU still reading active slot: lazily ping-pong to the other slot.
                            c.cpuSlot ^= 1;
                            if (c.cpuSlot == 1)
                                c.cpuSlot1UsedAt = now;
                        }
                    } else {
                        c.cpuSlot ^= 1;
                    }
                    auto& slot = c.cpuSlots[c.cpuSlot];
                    if (slot && slot->ok() && slot->m_size == size) {
                        const CRegion damage{0.0, 0.0, double(f.width), double(f.height)};
                        slot->update(f.fourcc, px, f.stride, damage);
                    } else {
                        slot = g_pHyprRenderer->createTexture(f.fourcc, px, f.stride, size, false, opaque);
                    }
                    c.tex = slot;
                }
                c.dmabuf    = false;
                c.frameKind = NSC_FRAME_CPU;
                c.bufferId  = 0;
                c.modifier  = 0;
            } else if (f.kind == NSC_FRAME_DMABUF && f.plane_count > 0 && f.plane_count <= 4) {
                for (uint32_t i = 0; i < f.plane_count; ++i) {
                    if (f.planes[i].fd < 0)
                        return nullptr;
                }
                deleteSyncSafe(c.cpuDrawSync);
                c.cpuSlots       = {};
                c.cpuSlot        = 0;
                c.cpuSlot1UsedAt = {};
                Aquamarine::SDMABUFAttrs attrs;
                attrs.success  = true;
                attrs.size     = Vector2D{double(f.width), double(f.height)};
                attrs.format   = f.fourcc;
                attrs.modifier = f.modifier;
                attrs.planes   = int(f.plane_count);
                for (uint32_t i = 0; i < f.plane_count; ++i) {
                    attrs.fds[i]     = f.planes[i].fd;
                    attrs.offsets[i] = f.planes[i].offset;
                    attrs.strides[i] = f.planes[i].stride;
                }
                if (!c.dmabuf || c.w != f.width || c.h != f.height || c.fourcc != f.fourcc || c.modifier != f.modifier || f.buffer_id == 0) {
                    c.tex.reset();
                    c.buffers.clear(); // layout/format/modifier changed or buffer_id unknown
                }
                auto known = f.buffer_id ? std::ranges::find(c.buffers, f.buffer_id, &SBufferTex::id) : c.buffers.end();
                if (known != c.buffers.end() && known->tex && known->tex->ok() && known->tex->m_size == attrs.size) {
                    c.tex = known->tex;
                    if (std::next(known) != c.buffers.end())
                        std::rotate(known, std::next(known), c.buffers.end());
                } else {
                    if (known != c.buffers.end())
                        c.buffers.erase(known);
                    const bool checkGl = g_pHyprRenderer->type() == Render::IHyprRenderer::RT_GL;
                    if (checkGl) {
                        for (int n = 0; n < MAX_GL_ERR_DRAIN && glGetError() != GL_NO_ERROR; ++n) {}
                    }
                    auto imported = g_pHyprRenderer->createTexture(attrs, opaque);
                    bool glOk     = true;
                    if (checkGl) {
                        for (int n = 0; n < MAX_GL_ERR_DRAIN; ++n) {
                            if (glGetError() == GL_NO_ERROR)
                                break;
                            glOk = false;
                        }
                    }
                    NSC_TRACE("cover %llu: %ux%u from video memory, buffer %llu imported: %s\n", static_cast<unsigned long long>(f.cover_id), f.width, f.height,
                              static_cast<unsigned long long>(f.buffer_id), imported && imported->ok() && glOk ? "ok" : "failed");
                    if (!imported || !imported->ok() || !glOk) {
                        // this GPU's driver doesn't take what the decoder exported: black for
                        // this frame, and the core sends pixels from the next one on
                        nsc_refuse_video_memory(f.cover_id);
                        c = SCachedTexture{};
                        return nullptr;
                    }
                    c.tex = std::move(imported);
                    if (f.buffer_id) {
                        while (c.buffers.size() >= MAX_BUFFER_TEXTURES) {
                            auto victim = std::ranges::find_if(c.buffers, [&](const SBufferTex& e) { return e.id != f.buffer_id && e.tex != c.tex; });
                            if (victim == c.buffers.end())
                                break;
                            c.buffers.erase(victim);
                        }
                        c.buffers.push_back(SBufferTex{.id = f.buffer_id, .tex = c.tex});
                    }
                }
                c.dmabuf    = true;
                c.frameKind = NSC_FRAME_DMABUF;
                c.bufferId  = f.buffer_id;
                c.modifier  = f.modifier;
            } else {
                return nullptr;
            }

            if (!c.tex || !c.tex->ok()) {
                c.tex.reset();
                c.generation = 0;
                return nullptr;
            }
            c.w          = f.width;
            c.h          = f.height;
            c.fourcc     = f.fourcc;
            c.generation = f.generation;
            return c.tex;
        }

    } // namespace

    int safeRound(double v, int fallback) {
        if (!std::isfinite(v))
            return fallback;
        return int(std::lround(std::clamp(v, -1e6, 1e6)));
    }

    void syncEpoch() {
        if (const auto epoch = nsc_epoch(); epoch != g_epoch) { // the core reset its covers
            g_textures.clear();
            nsc::nv12::releaseAll();
            nsc_release_deferred(0, 0);
            g_epoch = epoch;
        }
    }

    void pollCompletedDmaBufTokens() {
        nsc::nv12::pollCompletedTokens(&onDmaBufTokenCompleted);
    }

    void drainEvictedBuffers() {
        std::array<uint64_t, 64> ids;
        for (;;) {
            const size_t n = nsc_take_evicted_buffers(ids.data(), ids.size());
            if (n == 0)
                break;
            const size_t count = std::min(n, ids.size());
            const auto   begin = ids.begin();
            const auto   end   = begin + ptrdiff_t(count);
            nsc::nv12::evictBufferIds(ids.data(), count);
            for (auto& [coverId, cached] : g_textures) {
                if (!cached.buffers.empty())
                    std::erase_if(cached.buffers, [&](const SBufferTex& e) { return std::find(begin, end, e.id) != end; });
                if (cached.dmabuf && cached.bufferId && std::find(begin, end, cached.bufferId) != end) {
                    cached.tex.reset();
                    cached.bufferId   = 0;
                    cached.generation = 0;
                }
            }
            if (n < ids.size())
                break;
        }
    }

    // clip: where drawing is allowed (the draw is scissored to it); empty = the whole box
    void drawBlack(Render::CRenderContext& ctx, const CBox& box, int round, float roundingPower, const CRegion& clip) {
        const CRegion area = clip.empty() ? CRegion{box} : clip;
        g_painted.add(area);
        g_pHyprRenderer->draw(ctx, CRectPassElement::SRectData{.box = box, .color = CHyprColor{0.F, 0.F, 0.F, 1.F}, .round = round, .roundingPower = roundingPower}, area);
    }

    // Draw one resolved media frame (CPU NV12, 2-plane DMA-BUF / OPAQUE_FD NV12, or RGB ITexture).
    // Returns false if drawing failed (caller falls back to drawBlack for this frame).
    bool drawMediaFrame(Render::CRenderContext& ctx, const nsc_frame& f, const CBox& box, int round, float roundingPower, const CRegion& area, std::string_view what) {
        syncEpoch();
        if (f.width == 0 || f.height == 0)
            return false;

        if (f.fourcc == DRM_FORMAT_NV12) {
            const bool isOpaqueFd = (f.kind == NSC_FRAME_OPAQUE_FD);
            const bool isDmaBuf   = (f.kind == NSC_FRAME_DMABUF);
            const bool isGpu      = isDmaBuf || isOpaqueFd;
            const bool isCpu      = (f.kind == NSC_FRAME_CPU);
            if (!nsc::nv12::supported() || (!isCpu && !isGpu) || f.plane_count < 2 || (isCpu && !f.pixels) ||
                (isGpu && (f.planes[0].fd < 0 || f.planes[1].fd < 0))) {
                if (isCpu)
                    nsc_refuse_cpu_nv12(f.cover_id);
                else if (isGpu)
                    nsc_refuse_video_memory(f.cover_id);
                return false;
            }
            auto& c = g_textures[f.cover_id];
            deleteSyncSafe(c.cpuDrawSync);
            c.tex.reset();
            c.cpuSlots         = {};
            c.cpuSlot          = 0;
            c.cpuSlot1UsedAt   = {};
            c.buffers.clear();
            c.nv12GpuSuspended = false;
            c.cpuFallbackRun   = 0;
            c.nv12SuspendedAt  = {};
            const bool upToDate = c.nv12 && c.frameKind == f.kind && c.generation == f.generation && c.w == f.width && c.h == f.height &&
                (!isGpu || (c.modifier == f.modifier && c.bufferId == f.buffer_id));
            if (!upToDate) {
                const bool ok = isCpu ? nsc::nv12::uploadCpu(f.cover_id, f)
                                      : (isOpaqueFd ? nsc::nv12::importOpaqueFd(f.cover_id, f) : nsc::nv12::importDmaBuf(f.cover_id, f));
                if (!ok) {
                    nsc::nv12::evictCover(f.cover_id);
                    if (isCpu)
                        nsc_refuse_cpu_nv12(f.cover_id);
                    else
                        nsc_refuse_video_memory(f.cover_id);
                    c = SCachedTexture{};
                    return false;
                }
                c.nv12       = true;
                c.dmabuf     = isGpu;
                c.frameKind  = f.kind;
                c.w          = f.width;
                c.h          = f.height;
                c.fourcc     = f.fourcc;
                c.modifier   = isGpu ? f.modifier : 0;
                c.bufferId   = isGpu ? f.buffer_id : 0;
                c.generation = f.generation;
            }
            if (!nsc::nv12::drawCover(ctx, f.cover_id, box, area, float(round), roundingPower, 1.F, isGpu, isGpu ? f.buffer_id : 0)) {
                nsc::nv12::evictCover(f.cover_id);
                if (isCpu)
                    nsc_refuse_cpu_nv12(f.cover_id);
                else
                    nsc_refuse_video_memory(f.cover_id);
                c = SCachedTexture{};
                return false;
            }
            NSC_TRACE("%.*s: nv12 %s cover %ux%u at %.0f,%.0f %.0fx%.0f\n", int(what.size()), what.data(),
                      isOpaqueFd ? "opaque-fd" : (isDmaBuf ? "dmabuf" : "cpu"), f.width, f.height, box.x, box.y, box.w, box.h);
            g_painted.add(area);
            if (isGpu)
                fenceDmaBufIfNeeded(f.cover_id);
            return true;
        }

        const auto tex = textureFor(f);
        if (!tex)
            return false;
        NSC_TRACE("%.*s: cover %ux%u at %.0f,%.0f %.0fx%.0f\n", int(what.size()), what.data(), f.width, f.height, box.x, box.y, box.w, box.h);
        // Only draw black underneath covers that may contain transparent pixels (PNG/GIF with alpha);
        // opaque video covers (XRGB8888/XBGR8888) overwrite every pixel directly.
        if (!isOpaqueFourcc(f.fourcc))
            drawBlack(ctx, box, round, roundingPower, area);
        else
            g_painted.add(area);
        g_pHyprRenderer->draw(ctx, CTexPassElement::SRenderData{.tex = tex, .box = box, .round = round, .roundingPower = roundingPower}, area);
        if (f.kind == NSC_FRAME_DMABUF || f.kind == NSC_FRAME_OPAQUE_FD) {
            fenceDmaBufIfNeeded(f.cover_id);
        } else if (f.kind == NSC_FRAME_CPU && ensureGLCurrent()) {
            if (const auto it = g_textures.find(f.cover_id); it != g_textures.end()) {
                if (it->second.cpuDrawSync)
                    glDeleteSync(it->second.cpuDrawSync);
                it->second.cpuDrawSync = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
            }
        }
        return true;
    }

    // Blur or pixelate what the frame shows at box, taken from the image Hyprland draws the
    // frame from (see renderMonitorWithCovers), and draw it back there, only within clip.
    // The picture is halved with linear filtering, which averages 2x2 pixels, until one
    // pixel stands for `amount`; pixelate scales that up with nearest neighbour (blocks),
    // blur goes back up through the same sizes with linear filtering (smooth).
    // Uses at most 2 ping-pong workbuffers of size `steps[0]` (sub-rect viewport + custom UV)
    // borrowed from Hyprland's m_sizedWorkBuffers pool so multi-blur never thrashes its 8 slots.
    bool drawEffect(Render::CRenderContext& ctx, const SP<Render::ITexture>& image, const SCoverKind& kind, const CBox& box, const Vector2D& capturePos, int round,
                    float roundingPower, const CRegion& clip) {
        if (!image || kind.amount <= 0 || !std::isfinite(box.w) || !std::isfinite(box.h) || box.w < 1 || box.h < 1 || image->m_size.x < 1 || image->m_size.y < 1)
            return false;
        const auto mon = ctx.m_data.pMonitor.lock();
        const auto res = mon ? mon->resources() : WP<Monitor::CMonitorResources>{};
        if (res.expired())
            return false;
        // CMonitorResources::getUnusedWorkBuffer returns nullptr if imageDescription is expired.
        auto desc = image->m_imageDescription;
        if (desc.expired() && ctx.m_data.currentFB)
            desc = ctx.m_data.currentFB->imageDescription();
        if (desc.expired())
            desc = mon->m_imageDescription;
        if (desc.expired())
            desc = g_pHyprRenderer->workBufferImageDescription(ctx);
        if (desc.expired())
            return false;

        const CBox src = box.copy().translate(capturePos); // in the image
        // Never a buffer larger than the image, which the GPU has already taken: a zoomed box
        // is several times the screen, and a buffer past the GPU's texture limit takes the
        // compositor down (Hyprland asserts on an incomplete framebuffer). A box that large
        // gets larger blocks than asked for, never smaller ones.
        const Vector2D target{std::clamp(std::round(src.w / kind.amount), 1.0, std::floor(image->m_size.x)),
                              std::clamp(std::round(src.h / kind.amount), 1.0, std::floor(image->m_size.y))};
        // first to target * 2^k, the nearest such size to src, so that every halving after it
        // is exact: one pixel from 2x2
        int k = std::clamp(safeRound(std::log2(std::max(src.w / target.x, src.h / target.y))), 0, 12);
        // the same for the sizes it is halved from
        while (k > 0 && (target.x * (1 << k) > image->m_size.x || target.y * (1 << k) > image->m_size.y))
            --k;
        // Skip i == k when k >= 1: GL_LINEAR downsamples src straight to 2^(k-1) on entry and
        // upsamples 2^(k-1) straight to box on the final draw, cutting the largest FBO (-75%
        // VRAM) and 2 render passes while preserving exact halving ratios.
        const int                top = k > 0 ? k - 1 : 0;
        std::array<Vector2D, 25> steps;
        size_t                   stepCount = 0;
        for (int i = top; i >= 0; --i)
            steps[stepCount++] = target * double(1 << i);
        if (kind.kind == SCoverKind::BLUR)
            for (int i = 1; i <= top; ++i)
                steps[stepCount++] = target * double(1 << i);

        // Borrow at most 2 workbuffers of the largest step size (steps[0]) and ping-pong
        // between them using sub-rect boxes and custom UVs.
        const Vector2D                          poolSize = steps[0];
        std::array<SP<Render::IFramebuffer>, 2> fbPool;
        fbPool[0] = res->getUnusedWorkBuffer(DRM_FORMAT_ARGB8888, desc, poolSize);
        if (!fbPool[0] || fbPool[0]->m_size != poolSize)
            return false;
        if (stepCount > 1) {
            fbPool[1] = res->getUnusedWorkBuffer(DRM_FORMAT_ARGB8888, desc, poolSize);
            if (!fbPool[1] || fbPool[1]->m_size != poolSize)
                return false;
        }

        SP<Render::ITexture> tex      = image;
        Vector2D             fromSize = {};
        {
            const auto                          viewport = ctx.m_data.fbSize;
            const Hyprutils::Utils::CScopeGuard restoreViewport{[&] {
                if (viewport.x > 0 && viewport.y > 0)
                    g_pHyprRenderer->setViewport(0, 0, viewport.x, viewport.y);
            }};
            const auto                          state       = ctx.saveDrawState();
            const auto                          savedUVTL   = ctx.m_data.primarySurfaceUVTopLeft;
            const auto                          savedUVBR   = ctx.m_data.primarySurfaceUVBottomRight;
            const Hyprutils::Utils::CScopeGuard restoreUV{[&] {
                ctx.m_data.primarySurfaceUVTopLeft     = savedUVTL;
                ctx.m_data.primarySurfaceUVBottomRight = savedUVBR;
            }};
            ctx.m_data.renderModif.enabled = false;
            ctx.m_data.useNearestNeighbor  = false;
            for (size_t si = 0; si < stepCount; ++si) {
                const auto& size  = steps[si];
                const auto& fb    = fbPool[si & 1];
                const auto  bound = g_pHyprRenderer->bindTempFB(ctx, fb);
                ctx.m_data.fbSize = poolSize;
                g_pHyprRenderer->setProjectionType(ctx, Render::RPT_EXPORT);
                g_pHyprRenderer->setViewport(0, 0, poolSize.x, poolSize.y);
                const CRegion dstArea{CBox{{}, size}};
                if (si == 0) {
                    const double sx = size.x / src.w, sy = size.y / src.h;
                    g_pHyprRenderer->draw(ctx, CClearPassElement::SClearData{{0.F, 0.F, 0.F, 1.F}}, dstArea); // beyond the image (off screen)
                    g_pHyprRenderer->draw(ctx, CTexPassElement::SRenderData{.tex = tex, .box = {-src.x * sx, -src.y * sy, tex->m_size.x * sx, tex->m_size.y * sy}}, dstArea);
                } else {
                    const bool upsample = size.x > fromSize.x || size.y > fromSize.y;
                    if (upsample && fromSize.x >= 1.0 && fromSize.y >= 1.0) {
                        // Clamp to texel centers [0.5 .. fromSize - 0.5] on upsample so GL_LINEAR
                        // never bleeds stale pixels beyond the active sub-rect in poolSize.
                        ctx.m_data.primarySurfaceUVTopLeft     = {0.5 / poolSize.x, 0.5 / poolSize.y};
                        ctx.m_data.primarySurfaceUVBottomRight = {(fromSize.x - 0.5) / poolSize.x, (fromSize.y - 0.5) / poolSize.y};
                    } else {
                        ctx.m_data.primarySurfaceUVTopLeft     = {0.0, 0.0};
                        ctx.m_data.primarySurfaceUVBottomRight = {fromSize.x / poolSize.x, fromSize.y / poolSize.y};
                    }
                    g_pHyprRenderer->draw(ctx, CTexPassElement::SRenderData{.tex = tex, .box = {{}, size}, .allowCustomUV = true}, dstArea);
                }
                tex      = fb->getTexture();
                fromSize = size;
            }
        }
        const bool                          nearest = std::exchange(ctx.m_data.useNearestNeighbor, kind.kind == SCoverKind::PIXELATE);
        const Hyprutils::Utils::CScopeGuard restoreFilter{[&] { ctx.m_data.useNearestNeighbor = nearest; }};
        const bool                          subRect = fromSize != poolSize;
        if (subRect) {
            const auto                          savedUVTL = ctx.m_data.primarySurfaceUVTopLeft;
            const auto                          savedUVBR = ctx.m_data.primarySurfaceUVBottomRight;
            const Hyprutils::Utils::CScopeGuard restoreUV{[&] {
                ctx.m_data.primarySurfaceUVTopLeft     = savedUVTL;
                ctx.m_data.primarySurfaceUVBottomRight = savedUVBR;
            }};
            ctx.m_data.primarySurfaceUVTopLeft     = {0.0, 0.0};
            ctx.m_data.primarySurfaceUVBottomRight = {fromSize.x / poolSize.x, fromSize.y / poolSize.y};
            g_pHyprRenderer->draw(ctx, CTexPassElement::SRenderData{.tex = tex, .box = box, .round = round, .roundingPower = roundingPower, .allowCustomUV = true}, clip);
        } else {
            g_pHyprRenderer->draw(ctx, CTexPassElement::SRenderData{.tex = tex, .box = box, .round = round, .roundingPower = roundingPower}, clip);
        }
        return true;
    }

    // A window that wobbles isn't in its box: Hyprland draws it into a buffer of its own
    // and bends that through the window's transformers. Whatever goes over such a window
    // in the capture, its cover or the window itself drawn again, takes the same way, or
    // the window shows from behind a cover that stands still.
    // paint(canvas, user): draws it for the window standing still, into a buffer that starts
    // at the monitor pixel canvas.pos(). The result is drawn only within clip.
    // false: nothing was drawn (it doesn't bend after all, or there is no buffer).
    bool drawBentImpl(Render::CRenderContext& ctx, const PHLWINDOW& w, const PHLMONITOR& mon, const Vector2D& capturePos, const CRegion& clip,
                      void (*paint)(const CBox&, void*), void* user) {
        const auto& fx = w->effects();
        if (!fx.transformers())
            return false;
        const auto res = mon->resources();
        if (res.expired())
            return false;
        if (!std::isfinite(mon->m_scale) || mon->m_scale <= 0.0)
            return false;
        // the box Hyprland bends: the window with its decorations, as renderWindow has it
        const auto where   = w->presentation().renderPresentation();
        const CBox current = w->getFullWindowBoundingBox().translate(where.workspaceOffset + where.floatingOffset - mon->m_position);
        const auto plan    = fx.transformers()->plan(current, fx.transformedExtents(current));
        CBox       canvas  = Render::pixelBoxForLogical(plan.sourceBox.copy().expand(1.0 / mon->m_scale), mon->m_scale);
        if (plan.stages.empty() || canvas.empty() || !std::isfinite(canvas.w) || !std::isfinite(canvas.h) || canvas.w > 16384 || canvas.h > 16384)
            return false;
        // Quantize canvas to 64px buckets so wobbling windows reuse Hyprland's 8-slot
        // m_sizedWorkBuffers pool instead of allocating/destroying FBOs every frame.
        const auto quant64 = [](double v) { return std::min(16384.0, std::max(64.0, std::ceil(v / 64.0) * 64.0)); };
        canvas.width       = quant64(canvas.width);
        canvas.height      = quant64(canvas.height);
        auto targetDesc    = ctx.m_data.currentFB ? ctx.m_data.currentFB->imageDescription() : NColorManagement::PImageDescription{};
        if (targetDesc.expired())
            targetDesc = mon->m_imageDescription;
        if (targetDesc.expired())
            targetDesc = g_pHyprRenderer->workBufferImageDescription(ctx);
        if (targetDesc.expired())
            return false;
        auto bentSource = res->getUnusedWorkBuffer(DRM_FORMAT_ARGB8888, targetDesc, canvas.size());
        if (!bentSource || bentSource->m_size != canvas.size())
            return false;

        Render::SWindowTransformBuffer bent;
        {
            const auto                          viewport = ctx.m_data.fbSize;
            const Hyprutils::Utils::CScopeGuard restoreViewport{[&] {
                if (viewport.x > 0 && viewport.y > 0)
                    g_pHyprRenderer->setViewport(0, 0, viewport.x, viewport.y);
            }};
            // what paint adds is in the buffer's pixels, not the capture's
            const Hyprutils::Utils::CScopeGuard restorePainted{[&, painted = g_painted] { g_painted = painted; }};
            const auto                          state = ctx.saveDrawState();
            const auto                          bound = g_pHyprRenderer->bindTempFB(ctx, bentSource);
            const CRegion                       all{CBox{{}, canvas.size()}};
            ctx.m_data.renderModif        = {};
            ctx.m_data.useNearestNeighbor = false;
            ctx.m_data.damage             = all;
            ctx.m_data.fbSize             = canvas.size();
            g_pHyprRenderer->setProjectionType(ctx, Render::RPT_EXPORT);
            g_pHyprRenderer->setViewport(0, 0, canvas.w, canvas.h);
            g_pHyprRenderer->draw(ctx, CClearPassElement::SClearData{{0.F, 0.F, 0.F, 0.F}}, all);
            paint(canvas, user);
            bent = fx.transformers()->transform(ctx, {.framebuffer = bentSource, .box = canvas}, plan,
                                                Render::SWindowTransformContext{
                                                    .currentBox = current,
                                                    .inputBox   = plan.sourceBox,
                                                    .outputBox  = plan.outputBox,
                                                    .monitor    = mon,
                                                });
        }
        const auto tex = bent.success && bent.framebuffer ? bent.framebuffer->getTexture() : nullptr;
        if (!tex)
            return false;
        g_painted.add(clip);
        g_pHyprRenderer->draw(ctx, CTexPassElement::SRenderData{.tex = tex, .box = zoomed(mon, bent.box).translate(-capturePos)}, clip);
        return true;
    }

    // Every couple of seconds, drop textures of covers the core has already closed.
    void pruneTextures(std::chrono::steady_clock::time_point now) {
        if (g_lastPrune != std::chrono::steady_clock::time_point{} && now - g_lastPrune < PRUNE_EVERY)
            return;
        pruneTexturesNow();
    }

    void pruneTexturesNow() {
        g_lastPrune = std::chrono::steady_clock::now();
        pollCompletedDmaBufTokens();
        drainEvictedBuffers();
        for (auto it = g_textures.begin(); it != g_textures.end();) {
            if (!nsc_cover_alive(it->first)) {
                nsc::nv12::evictCover(it->first);
                nsc_release_deferred(it->first, 0);
                it = g_textures.erase(it);
            } else {
                if (it->second.nv12GpuSuspended && it->second.nv12SuspendedAt != std::chrono::steady_clock::time_point{} &&
                    g_lastPrune - it->second.nv12SuspendedAt >= NV12_SUSPEND_TTL) {
                    nsc::nv12::evictCover(it->first);
                    it->second.nv12GpuSuspended = false;
                    it->second.cpuFallbackRun   = 0;
                    it->second.nv12SuspendedAt  = {};
                }
                ++it;
            }
        }
    }

    bool hasCachedPaintResources() {
        return !g_textures.empty();
    }

    void onCaptureIdle() {
        g_textures.clear();
        nsc::nv12::releaseAll();
        nsc_release_deferred(0, 0);
        g_lastPrune = {};
    }

    void releasePaint() {
        g_textures.clear();
        nsc::nv12::releaseAll();
        nsc_release_deferred(0, 0);
        g_lastPrune = {};
        g_epoch     = 0;
    }

} // namespace nsc
