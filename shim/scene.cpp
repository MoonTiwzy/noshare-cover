// Capture frames drawn without transparent surfaces, and the software cursor over covers.

#include "shim.hpp"

#include <ranges>
#include <utility>

#include "desktop/state/LayerState.hpp"
#include "desktop/state/WindowState.hpp"
#include "managers/SessionLockManager.hpp"
#include "pointer/PointerManager.hpp"
#include "render/Renderer.hpp"
#include "render/scene/MonitorScene.hpp"

namespace nsc {

    namespace {

        // IFramebuffer keeps its texture protected; a pointer to the member formed through a
        // derived class reaches it.
        struct SFramebufferAccess : Render::IFramebuffer {
            static SP<Render::ITexture>& texture(Render::IFramebuffer& fb) {
                return fb.*(&SFramebufferAccess::m_tex);
            }
        };

    } // namespace

    STransparentOn transparentOn(const PHLMONITOR& mon, const Vector2D& capturePos, const Vector2D& captureSize, bool isRegion, const SCaptureClient& client) {
        STransparentOn   out;
        constexpr double REGION_MARGIN = 64.0;
        const CBox       captureRect{-REGION_MARGIN, -REGION_MARGIN, captureSize.x + 2.0 * REGION_MARGIN, captureSize.y + 2.0 * REGION_MARGIN};
        const auto       inCapture = [&](const CBox& box) { return !isRegion || captureSize.x < 1 || captureSize.y < 1 || box.overlaps(captureRect); };
        const auto       hidden    = [](const auto& v) { return v && v->m_ruleApplicator && v->m_ruleApplicator->noScreenShare().valueOrDefault(); };
        if (const auto& ws = Desktop::windowState()) {
            for (const auto& w : ws->windows()) {
                if (!hidden(w))
                    continue;
                const auto geo = windowGeo(w, mon, capturePos);
                if (!geo || !inCapture(geo->area))
                    continue;
                if (transparentCover(ruleValuesFor(w)))
                    out.keys.insert(reinterpret_cast<uintptr_t>(w.get()));
            }
        }
        if (const auto& ls = Desktop::layerState()) {
            for (const auto& l : ls->layers()) {
                if (!hidden(l) || !viewVisible(l) || l->m_monitor.lock() != mon || layerHiddenByFullscreen(l, mon))
                    continue;
                if (isRegion) {
                    const auto pos  = l->position(Desktop::View::IGeometric::GEOMETRIC_CURRENT);
                    const auto size = l->size(Desktop::View::IGeometric::GEOMETRIC_CURRENT);
                    const auto box  = zoomed(mon, CBox{pos.x, pos.y, std::max(size.x, 5.0), std::max(size.y, 5.0)}.translate(-mon->m_position).scale(mon->m_scale)).translate(-capturePos);
                    if (!inCapture(box))
                        continue;
                }
                if (transparentCover(ruleValuesFor(l)))
                    out.keys.insert(reinterpret_cast<uintptr_t>(l.get()));
            }
        }
        const auto now     = std::chrono::steady_clock::now();
        const auto applies = [&](const SRuleValues& rules) { return transparentCover(rules) && !client.sees(rules); };
        out.closing        = std::ranges::any_of(g_closing, [&](const SClosing& c) { return c.mon.lock() == mon && (!c.holdUntil || now < *c.holdUntil) && applies(c.rules); }) ||
            // gone since the last frame: trackClosed makes it a closing one only after this
            // check, and the first frame of its fade-out must not show it either
            std::ranges::any_of(g_lastCovers, [&](const auto& kv) { return !out.keys.contains(kv.first) && kv.second.mon.lock() == mon && applies(kv.second.rules); });
        return out;
    }

    CSceneSwap::CSceneSwap(Render::CRenderContext& ctx, const PHLMONITOR& mon, const std::unordered_set<uintptr_t>& left, bool cursor) {
        const auto res = mon->resources();
        // locked: the mirror holds the lock screen, nothing to leave out
        if (res.expired() || !res->hasMirrorFB() || mon->isMirror() || (g_pSessionLockManager && g_pSessionLockManager->isSessionLocked()))
            return;
        const auto mirror = res->mirrorFB();
        const auto size   = mon->m_transformedSize;
        if (!mirror || mirror->m_size != size)
            return;
        auto desc = mirror->imageDescription();
        if (desc.expired())
            desc = mon->m_imageDescription;
        if (desc.expired() && g_pHyprRenderer)
            desc = g_pHyprRenderer->workBufferImageDescription(ctx);
        if (desc.expired())
            return;
        // Borrow a monitor-sized work buffer from CMonitorResources::m_workBuffers: it
        // already shares res->m_stencilTex (needed by blur under ignore_alpha layers) and
        // auto-expires after 5s of idle without holding a separate stencil or FBO.
        auto fb = res->getUnusedWorkBuffer(mirror->m_drmFormat, desc);
        if (!fb || fb->m_size != size) {
            NSC_TRACE("scene: can't draw %s without the transparent surfaces\n", mon->m_name.c_str());
            return;
        }
        const auto               zoom = zoomBox(mon);
        SP<Render::IFramebuffer> out  = fb;
        if (zoom) {
            // Omit size so m_workBuffers is reused instead of allocating an extra monitor-sized
            // FBO in m_sizedWorkBuffers.
            out = res->getUnusedWorkBuffer(mirror->m_drmFormat, desc);
            if (!out || out->m_size != size) {
                NSC_TRACE("scene: can't draw zoomed %s without the transparent surfaces\n", mon->m_name.c_str());
                return;
            }
        }

        {
            const auto                          shown = suppressNoScreenShare(left);
            const Hyprutils::Utils::CScopeGuard hideAgain{[&] { restoreNoScreenShare(shown); }};
            const auto                          state    = ctx.saveDrawState(); // render data, backdrops and the blur flag below
            const bool                          capture  = ctx.m_renderingCapture;
            const bool                          feedback = ctx.m_blockSurfaceFeedback;
            const Hyprutils::Utils::CScopeGuard flags{[&] {
                ctx.m_renderingCapture     = capture;
                ctx.m_blockSurfaceFeedback = feedback;
            }};
            ctx.m_renderingCapture     = true;
            ctx.m_blockSurfaceFeedback = true;  // the surfaces had their frame already
            mon->m_blurFBShouldRender  = false; // the cached blur is the main frame's to update

            const auto    bound = g_pHyprRenderer->bindTempFB(ctx, fb);
            const CRegion full{CBox{{}, size}};
            ctx.m_data.mainFB      = fb;
            ctx.m_data.fbSize      = size;
            ctx.m_data.damage      = full;
            ctx.m_data.finalDamage = full;
            g_pHyprRenderer->setProjectionType(ctx, Render::RPT_MONITOR);
            g_pHyprRenderer->setViewport(0, 0, size.x, size.y);
            g_pHyprRenderer->draw(ctx, CClearPassElement::SClearData{{0.F, 0.F, 0.F, 0.F}}, full);
            {
                // into a pass of its own: the frame's pass is drawn when the capture ends, over the covers
                Render::CRenderPass pass;
                const auto          redirect = g_pHyprRenderer->redirectPass(ctx, &pass);
                const auto          now      = Time::steadyNow();
                Render::CMonitorScene{mon}.draw(ctx, now);
                // a software cursor is drawn into the frame, so the mirror image has it; here
                // for a capture that asked for the cursor or mirrors that picture (a stream)
                if (cursor && g_pHyprRenderer->shouldRenderCursor()) {
                    CRegion damage = full;
                    Pointer::mgr()->renderSoftwareCursorsFor(ctx, mon, now, damage);
                }
                pass.render(ctx, full);
            }
            if (out != fb) {
                const auto fbTex = fb->getTexture();
                if (!fbTex)
                    return;
                // the mirror image is taken after the cursor zoom (see recordZoom)
                const auto boundOut = g_pHyprRenderer->bindTempFB(ctx, out);
                g_pHyprRenderer->draw(ctx, CClearPassElement::SClearData{{0.F, 0.F, 0.F, 0.F}}, full);
                g_pHyprRenderer->draw(ctx, CTexPassElement::SRenderData{.tex = fbTex, .box = *zoom}, full);
            }
        }
        const auto outTex = out->getTexture();
        if (!outTex)
            return;
        NSC_TRACE("scene: %s drawn without %zu transparent surface(s)\n", mon->m_name.c_str(), left.size());
        m_mirror = mirror;
        m_outFB  = std::move(out);
        m_real   = std::exchange(SFramebufferAccess::texture(*mirror), outTex);
    }

    void CSceneSwap::restoreMirror() {
        if (m_mirror) {
            SFramebufferAccess::texture(*m_mirror) = std::move(m_real);
            m_mirror.reset();
        }
    }

    CSceneSwap::~CSceneSwap() {
        restoreMirror();
    }

    // A software cursor is part of the monitor's image, and the covers went over it: draw
    // it again on top, only where something was painted (elsewhere the image still has it).
    // A hardware cursor that the client asked for is added by Hyprland when the capture
    // ends, over everything already.
    // cursor: the image has the software cursor. Hyprland's picture of the monitor always
    // does, also in a capture that didn't ask for the cursor: there it is everywhere but
    // over the covers, unless it is drawn here too. The scene without transparent surfaces
    // has it for a capture that asked and for one by a client that sees no hidden surface.
    void cursorOverCovers(Render::CRenderContext& ctx, const PHLMONITOR& mon, const Vector2D& capturePos, bool cursor) {
        if (!cursor || !g_cfgCursorOverCovers || !g_cfgCursorOverCovers->value() || g_painted.empty() || !Pointer::mgr() || !g_pHyprRenderer ||
            !Pointer::mgr()->softwareLockedFor(mon) || !g_pHyprRenderer->shouldRenderCursor())
            return;
        const auto          state = ctx.saveDrawState();
        Render::CRenderPass pass;
        {
            const auto redirect = g_pHyprRenderer->redirectPass(ctx, &pass);
            CRegion    damage   = g_painted;
            Pointer::mgr()->renderSoftwareCursorsFor(ctx, mon, Time::steadyNow(), damage, Pointer::mgr()->untransformedPosition() - mon->m_position, true, true);
        }
        // where the image has it: under cursor zoom that's the zoomed frame (see recordZoom)
        const auto zoom               = zoomBox(mon);
        ctx.m_data.renderModif        = {};
        ctx.m_data.renderModif.modifs = {{Render::SRenderModifData::RMOD_TYPE_SCALE, float(zoomScale(mon))},
                                         {Render::SRenderModifData::RMOD_TYPE_TRANSLATE, (zoom ? zoom->pos() : Vector2D{}) - capturePos}};
        ctx.m_data.noSimplify         = true;
        pass.render(ctx, g_painted);
    }

} // namespace nsc
