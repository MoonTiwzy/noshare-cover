// Covers in the capture frame: media, blur and pixelate, black where nothing else fits, and
// what is stacked above a hidden surface drawn again over its cover.
// Texture/media/effect helpers live in paint_media.cpp and border redraw in paint_border.cpp
// so this TU stays lean and free of std::format instantiations.

#include "shim.hpp"

#include <algorithm>
#include <array>
#include <numeric>
#include <ranges>
#include <utility>
#include <vector>

#include "desktop/state/LayerState.hpp"
#include "desktop/state/WindowState.hpp"
#include "desktop/view/Popup.hpp"
#include "desktop/view/WLSurface.hpp"
#include "desktop/view/window/WindowEffectsController.hpp"
#include "managers/fullscreen/FullscreenController.hpp"
#include "protocols/core/Compositor.hpp"
#include "render/Renderer.hpp"

#include <hyprutils/utils/ScopeGuard.hpp>

// The screencast frame's m_session is private (see capture.cpp).
#define private public
#include "managers/screenshare/ScreenshareManager.hpp"
#undef private

namespace nsc {

    namespace {

        // Popups (menus, tooltips) of a hidden window or layer: blurred or pixelated like it,
        // otherwise black like Hyprland does.
        template <class V>
        void paintPopupBoxes(Render::CRenderContext& ctx, const V& view, const Vector2D& baseOffset, const PHLMONITOR& mon, const Vector2D& capturePos, const CBox& captureRect,
                             const SP<Render::ITexture>& image, const SCoverKind& kind) {
            const auto head = view->popupHead();
            if (!head)
                return;
            const bool effect = kind.kind == SCoverKind::BLUR || kind.kind == SCoverKind::PIXELATE;
            head->breadthfirst(
                [&](SP<Desktop::View::CPopup> popup, void*) {
                    if (!popup || !popup->wlSurface() || !popup->wlSurface()->resource() || !viewVisible(popup))
                        return;
                    const auto rel = popup->coordsRelativeToParent();
                    popup->wlSurface()->resource()->breadthfirst(
                        [&](SP<CWLSurfaceResource> surf, const Vector2D& local, void*) {
                            const auto box = zoomed(mon, CBox{baseOffset + rel + local, surf->m_current.size}.translate(-mon->m_position).scale(mon->m_scale)).translate(-capturePos);
                            if (box.w < 1 || box.h < 1 || (!captureRect.empty() && !box.overlaps(captureRect)))
                                return;
                            if (effect && drawEffect(ctx, image, kind, box, capturePos, 0, 2.F, CRegion{box}))
                                g_painted.add(box);
                            else
                                drawBlack(ctx, box);
                        },
                        nullptr);
                },
                nullptr);
        }

        // Window cover for another plugin's rect: same rules as for the window itself.
        // size: of the rect, in capture pixels. cover: the core's id of the media it shows or
        // waits for (0: none), for the pump.
        bool resolveCoverForWindowAddress(uint64_t address, const Vector2D& size, uint64_t& cover, nsc_frame& out) {
            cover = 0;
            out   = {};
            if (!address)
                return false;
            for (const auto& w : Desktop::windowState()->windows()) {
                if (!w || reinterpret_cast<uintptr_t>(w.get()) != address)
                    continue;
                const auto rules = ruleValuesFor(w);
                if (coverKind(rules).kind != SCoverKind::MEDIA)
                    return false; // another plugin's picture of it can only be blacked out
                const auto req   = playRequest(rules, size);
                const bool ready = nsc_resolve(&req, &out);
                cover            = out.cover_id; // also while it is still being opened
                return ready;
            }
            return false;
        }

        // The part of a surface's buffer the client shows (its wp_viewporter source), as texture
        // UVs, computed like Hyprland's calculateUVForSurface; nullopt for the whole buffer.
        std::optional<std::pair<Vector2D, Vector2D>> viewportUV(const SP<CWLSurfaceResource>& surf) {
            const auto& st = surf->m_current;
            if (!st.viewport.hasSource || st.bufferSize.x <= 0 || st.bufferSize.y <= 0)
                return std::nullopt;
            // viewporter order: buffer transform, then buffer scale, then the source crop
            const Vector2D size = st.transform % 2 == 1 ? Vector2D{st.bufferSize.y, st.bufferSize.x} : st.bufferSize;
            CBox           src  = st.viewport.source;
            src.scale(st.scale);
            src.transform(Math::wlTransformToHyprutils(Math::invertTransform(st.transform)), size.x, size.y);
            const Vector2D topLeft{src.x / st.bufferSize.x, src.y / st.bufferSize.y};
            const Vector2D bottomRight{(src.x + src.width) / st.bufferSize.x, (src.y + src.height) / st.bufferSize.y};
            if (bottomRight.x < 0.00001 || bottomRight.y < 0.00001)
                return std::nullopt;
            return std::pair{topLeft, bottomRight};
        }

        // Draw a client surface's texture into box (its logical size), cropped to what the
        // client shows. Chromium keeps an oversized buffer and shows a viewporter crop of it:
        // drawn whole, the page shrank into a corner of the window and blur filled the rest.
        void drawSurfaceTexture(Render::CRenderContext& ctx, const SP<CWLSurfaceResource>& surf, CTexPassElement::SRenderData data, const CRegion& damage) {
            const auto uv = viewportUV(surf);
            if (!uv) {
                g_pHyprRenderer->draw(ctx, data, damage);
                return;
            }
            auto&                         rd          = ctx.m_data;
            const auto                    topLeft     = rd.primarySurfaceUVTopLeft;
            const auto                    bottomRight = rd.primarySurfaceUVBottomRight;
            Hyprutils::Utils::CScopeGuard restore{[&] {
                rd.primarySurfaceUVTopLeft     = topLeft;
                rd.primarySurfaceUVBottomRight = bottomRight;
            }};
            rd.primarySurfaceUVTopLeft     = uv->first;
            rd.primarySurfaceUVBottomRight = uv->second;
            data.allowCustomUV             = true;
            g_pHyprRenderer->draw(ctx, data, damage);
        }

        // Draw a layer again from its surface textures with its alpha, limited to clip.
        void redrawLayer(Render::CRenderContext& ctx, const PHLLS& l, const CRegion& clip, const PHLMONITOR& mon, const Vector2D& capturePos) {
            const auto res = l->resource();
            if (!res)
                return;
            float alpha = 1.F;
            for (uint8_t k = 0; k < Desktop::View::LS_ALPHA_LAST; ++k)
                alpha *= l->alpha().get(k)->value();
            const auto base = l->position(Desktop::View::IGeometric::GEOMETRIC_CURRENT);
            res->breadthfirst(
                [&](SP<CWLSurfaceResource> surf, const Vector2D& local, void*) {
                    const auto tex = surf->m_current.texture;
                    if (!tex)
                        return;
                    const auto box = zoomed(mon, CBox{base + local, surf->m_current.size}.translate(-mon->m_position).scale(mon->m_scale)).translate(-capturePos);
                    if (box.w >= 1 && box.h >= 1)
                        drawSurfaceTexture(ctx, surf, CTexPassElement::SRenderData{.tex = tex, .box = box, .a = alpha, .clipRegion = clip}, clip);
                },
                nullptr);
        }

        // Take an opaque box out of a region, but keep its r x r corners: a rounded window
        // is transparent there, and whatever is below would show through. The window is
        // drawn again over its corners afterwards (see paintCovers).
        void subtractRounded(CRegion& region, const CBox& b, int r) {
            r = std::clamp(r, 0, int(std::min(b.w, b.h) / 2));
            region.subtract(CBox{b.x + r, b.y, b.w - 2 * r, b.h});
            region.subtract(CBox{b.x, b.y + r, b.w, b.h - 2 * r});
        }

        // Draw a window again from its surface textures, with its alpha, rounding and blur,
        // limited to clip. Used for windows above a hidden one: the cover went over them, and
        // this puts them back on top of it.
        // canvas: draw it as it stands still into a buffer that starts at this monitor pixel
        // (see drawBent), without blur: there is nothing under it to blur there. Nor under an
        // opaque window, as in Hyprland.
        void redrawWindow(Render::CRenderContext& ctx, const PHLWINDOW& w, const SWinGeo& geo, const CRegion& clip, const PHLMONITOR& mon, const Vector2D& capturePos,
                          const Vector2D* canvas = nullptr) {
            const auto res = w->resource();
            if (!res)
                return;
            Vector2D base = geo.pos;
            if (!w->backend().isX11())
                base -= windowClientGeometryPos(w);
            const bool   blur  = !canvas && !geo.opaque && blurEnabled() && !(w->m_ruleApplicator && w->m_ruleApplicator->noBlur().valueOrDefault());
            const double zoom  = zoomScale(mon);
            const int    round = (canvas && std::isfinite(zoom) && zoom > 0.0) ? safeRound(geo.round / zoom) : geo.round;
            const float  alpha = windowAlpha(w);
            const float  fade  = windowFade(w);
            const double scale = (std::isfinite(mon->m_scale) && mon->m_scale > 0.0) ? mon->m_scale : 1.0;
            res->breadthfirst(
                [&](SP<CWLSurfaceResource> surf, const Vector2D& local, void*) {
                    const auto tex = surf->m_current.texture;
                    if (!tex)
                        return;
                    const bool main = surf == res;
                    const CBox px   = CBox{base + local, surf->m_current.size}.translate(-mon->m_position).scale(scale);
                    const auto box  = geo.tile.x > 0 ? CBox{geo.box.pos() + (base + local - geo.pos) * geo.tile, surf->m_current.size * geo.tile} :
                        canvas ? px.copy().translate(-*canvas) : zoomed(mon, px).translate(-capturePos);
                    if (box.w < 1 || box.h < 1)
                        return;
                    drawSurfaceTexture(ctx, surf,
                                       CTexPassElement::SRenderData{
                                           .tex                   = tex,
                                           .box                   = box,
                                           .a                     = alpha,
                                           .blurA                 = fade, // the blur fades with the window, as in Hyprland
                                           .round                 = main ? round : 0,
                                           .roundingPower         = geo.roundingPower,
                                           .blur                  = main && blur,
                                           .blockBlurOptimization = true, // blur what is really under it (the cover), not the cached wallpaper
                                           // the damage clip alone isn't enough: the blur pass draws the blurred
                                           // background over the whole box unless clipRegion is set
                                           .clipRegion = clip,
                                       },
                                       clip);
                },
                nullptr);
        }

        // Rects from other plugins (noshare_cover_api.h): an overview's tiles of hidden windows,
        // and of the windows over them.
        struct STile {
            nsc_extra_rect r;
            PHLWINDOW      w;     // none for a cover
            SWinGeo        geo;   // of w on the tile
            CBox           box;   // of the cover, capture pixels
            CBox           global;
            CRegion        drawn; // where the cover went

            bool on(const STile& below) const {
                return !r.group || r.group == below.r.group;
            }
        };

        // Bottom to top. revealed: hidden windows this client sees as they are (see revealFor).
        std::vector<STile> tilesOn(const PHLMONITOR& mon, const Vector2D& capturePos, const std::unordered_set<uintptr_t>& revealed) {
            std::vector<STile> out;
            if (!nsc_has_extra_rects())
                return out;
            std::vector<nsc_extra_rect> rects(16);
            const size_t                n = nsc_extra_rects(mon->m_id, rects.data(), rects.size());
            if (n > rects.size()) {
                rects.resize(n);
                nsc_extra_rects(mon->m_id, rects.data(), rects.size());
            } else
                rects.resize(n);

            const double                  scale  = (std::isfinite(mon->m_scale) && mon->m_scale > 0.0) ? mon->m_scale : 1.0;
            const bool                    region = capturePos != Vector2D{};
            std::unordered_set<uintptr_t> covered;
            for (const auto& r : rects) {
                if (!std::isfinite(r.x) || !std::isfinite(r.y) || !std::isfinite(r.w) || !std::isfinite(r.h))
                    continue;
                const CBox global{r.x, r.y, std::max(r.w, 1.0), std::max(r.h, 1.0)};
                const auto exact = zoomed(mon, global.copy().translate(-mon->m_position).scale(scale)).translate(-capturePos);
                if (!std::isfinite(exact.w) || !std::isfinite(exact.h) || exact.w <= 0 || exact.h <= 0)
                    continue;
                if (r.fill != NOSHARE_COVER_TILE_WINDOW) {
                    if (r.window && revealed.contains(uintptr_t(r.window)))
                        continue;
                    // whole pixels, outwards: CRegion cuts fractions off, and a line of the window would
                    // show along the edge of its cover. What the scale adds in the ninth digit is none.
                    const double left = std::floor(exact.x + 1e-3), top = std::floor(exact.y + 1e-3);
                    const CBox   box{left, top, std::ceil(exact.x + exact.w - 1e-3) - left, std::ceil(exact.y + exact.h - 1e-3) - top};
                    if (box.w < 1 || box.h < 1)
                        continue;
                    covered.insert(uintptr_t(r.window));
                    out.push_back(STile{.r = r, .box = box, .global = global});
                    continue;
                }
                // Never a hidden window from its real content, nor one that the other plugin still
                // counts as hidden: that one came as a cover before.
                if (!r.window || covered.contains(uintptr_t(r.window)))
                    continue;
                const auto& all = Desktop::windowState()->windows();
                const auto  it  = std::ranges::find_if(all, [&](const auto& w) { return reinterpret_cast<uintptr_t>(w.get()) == r.window; });
                if (it == all.end() || !(*it)->mapped() || !(*it)->resource() || !(*it)->m_ruleApplicator || (*it)->m_ruleApplicator->noScreenShare().valueOrDefault() ||
                    windowFade(*it) == 0.F)
                    continue;
                const auto& w = *it;
                SWinGeo     g;
                g.pos           = w->position(Desktop::View::IGeometric::GEOMETRIC_CURRENT);
                g.size          = w->size(Desktop::View::IGeometric::GEOMETRIC_CURRENT);
                // whole pixels, like a window on the desktop: a region would cut off the last line
                const Vector2D from = exact.pos().round(), to = (exact.pos() + exact.size()).round();
                g.box  = CBox{from, to - from};
                g.area = g.box;
                if (g.box.w < 1 || g.box.h < 1)
                    continue;
                g.tile          = {g.box.w / std::max(g.size.x, 5.0), g.box.h / std::max(g.size.y, 5.0)};
                g.corner        = safeRound(r.rounding * scale * zoomScale(mon));
                g.round         = region ? 0 : g.corner;
                g.roundingPower = region ? 2.F : w->presentation().roundingPower();
                g.opaque        = (r.flags & NOSHARE_COVER_TILE_OPAQUE) && windowFade(w) >= 1.F;
                out.push_back(STile{.r = r, .w = w, .geo = g, .global = global});
            }
            return out;
        }

        // The windows after `from` that let nothing through, out of a region. A pixel less on every
        // side: at their edges the other plugin's picture is mixed with what is below them.
        void subtractTilesOver(CRegion& region, const std::vector<STile>& tiles, size_t from) {
            for (size_t k = from + 1; k < tiles.size(); ++k) {
                const auto& t = tiles[k];
                if (!t.w || !t.geo.opaque || !t.on(tiles[from]))
                    continue;
                const auto&  b    = t.geo.box;
                const double left = std::ceil(b.x) + 1, top = std::ceil(b.y) + 1;
                const CBox   inner{left, top, std::floor(b.x + b.w) - 1 - left, std::floor(b.y + b.h) - 1 - top};
                if (inner.w >= 1 && inner.h >= 1)
                    subtractRounded(region, inner, t.geo.corner);
            }
        }

        void paintExtraRects(Render::CRenderContext& ctx, const PHLMONITOR& mon, const Vector2D& capturePos, const CBox& captureRect, const std::unordered_set<uintptr_t>& revealed,
                             uintptr_t session) {
            auto         tiles = tilesOn(mon, capturePos, revealed);
            const double scale = ((std::isfinite(mon->m_scale) && mon->m_scale > 0.0) ? mon->m_scale : 1.0) * zoomScale(mon);

            // The other plugin's picture may be dimmed there, so what went over it is too: once
            // for a group, with everything of it in place.
            const auto dim = [&](size_t from, size_t to) {
                CRegion above;
                for (size_t i = to; i-- > from;) {
                    const auto& t = tiles[i];
                    if (t.w || t.drawn.copy().empty())
                        continue;
                    CRegion area{t.drawn};
                    area.subtract(above);
                    above.add(t.drawn);
                    if (t.r.brightness >= 1.0 || area.empty())
                        continue;
                    g_pHyprRenderer->draw(
                        ctx, CRectPassElement::SRectData{.box = t.box, .color = CHyprColor{0.F, 0.F, 0.F, float(1.0 - t.r.brightness)}, .round = safeRound(t.r.rounding * scale)}, area);
                }
            };

            size_t first = 0; // of the group
            for (size_t i = 0; i < tiles.size(); ++i) {
                auto& t = tiles[i];
                if (t.r.group != tiles[first].r.group) {
                    dim(first, i);
                    first = i;
                }
                if (t.w) {
                    CRegion below;
                    for (size_t k = 0; k < i; ++k)
                        if (!tiles[k].w && t.on(tiles[k]))
                            below.add(tiles[k].drawn);
                    subtractTilesOver(below, tiles, i);
                    if (below.empty())
                        continue;
                    CRegion region{below};
                    region.intersect(CRegion{t.geo.box});
                    if (!region.empty()) {
                        NSC_TRACE("window %s: redrawn over a cover on a tile\n", windowClass(t.w).c_str());
                        redrawWindow(ctx, t.w, t.geo, region, mon, capturePos);
                    }
                    if (t.r.flags & NOSHARE_COVER_TILE_BORDER)
                        redrawBorder(ctx, t.w, t.geo, below, mon);
                    continue;
                }

                CRegion clip{t.box};
                if (!captureRect.empty())
                    clip.intersect(captureRect);
                subtractTilesOver(clip, tiles, i);
                if (clip.empty())
                    continue;
                t.drawn         = clip;
                const int round = safeRound(t.r.rounding * scale);
                if (t.r.fill == NOSHARE_COVER_FILL_WINDOW) {
                    uint64_t   cover = 0;
                    nsc_frame  frame{};
                    const bool ready = resolveCoverForWindowAddress(t.r.window, t.box.size(), cover, frame);
                    // a video plays on the tile, and a cover still being opened shows up there,
                    // also on a still screen: the pump repaints the tile as for the window
                    if (cover)
                        g_animBoxes.push_back({mon, t.global, cover, session});
                    if (ready && drawMediaFrame(ctx, frame, t.box, round, 2.F, clip, "extra rect"))
                        continue;
                }
                drawBlack(ctx, t.box, round, 2.F, clip);
            }
            dim(first, tiles.size());
        }

        bool windowPinned(const PHLWINDOW& w) {
            return static_cast<bool>(w->m_state & Desktop::View::WINDOW_STATE_PINNED);
        }

        // Capture pixel extents -> global logical box clamped to full, so pumpTick damages only
        // the visible portion of a partially occluded or region-clipped cover.
        CBox visibleDamageBox(const PHLMONITOR& mon, const Vector2D& capturePos, const CRegion& clip, const CBox& full) {
            CRegion tmp = clip;
            CBox    ext = tmp.getExtents();
            if (ext.empty())
                return {};
            ext.translate(capturePos);
            if (const auto z = zoomBox(mon); z && z->w > 0 && z->h > 0 && mon->m_transformedSize.x > 0 && mon->m_transformedSize.y > 0) {
                const double ix = mon->m_transformedSize.x / z->w;
                const double iy = mon->m_transformedSize.y / z->h;
                ext             = CBox{(ext.x - z->x) * ix, (ext.y - z->y) * iy, ext.w * ix, ext.h * iy};
            }
            if (std::isfinite(mon->m_scale) && mon->m_scale > 0.0)
                ext.scale(1.0 / mon->m_scale);
            ext.translate(mon->m_position);
            ext.expand(1.0);
            return full.intersection(ext);
        }

    } // namespace

    // Everything drawn over Hyprland's image in this capture frame (capture pixels): covers,
    // effects, black boxes. A software cursor under it is drawn again (cursorOverCovers).
    CRegion g_painted;

    // One hidden surface's cover at box (capture pixels), only within clip (empty: the whole
    // box): its media, its own picture blurred or pixelated, or black when there is nothing
    // to show. what: the surface, for the trace.
    // Returns the core's id of the media it shows or waits for (0: none), for the pump.
    uint64_t paintCover(Render::CRenderContext& ctx, const SP<Render::ITexture>& image, std::string_view what, const SRuleValues& rules, const CBox& box, const Vector2D& capturePos,
                        int round, float roundingPower, const CRegion& clip) {
        const auto    kind  = coverKind(rules);
        const CRegion area  = clip.empty() ? CRegion{box} : clip;
        uint64_t      cover = 0;
        switch (kind.kind) {
            case SCoverKind::MEDIA: {
                const auto req = playRequest(rules, box.size());
                nsc_frame  f{};
                const bool ready = nsc_resolve(&req, &f);
                cover            = f.cover_id; // also while it is still being opened
                if (ready && drawMediaFrame(ctx, f, box, round, roundingPower, area, what))
                    return cover;
                NSC_TRACE("%.*s: no cover frame yet\n", int(what.size()), what.data());
                break;
            }
            case SCoverKind::BLUR:
            case SCoverKind::PIXELATE:
                if (drawEffect(ctx, image, kind, box, capturePos, round, roundingPower, area)) {
                    NSC_TRACE("%.*s: %s %d at %.0f,%.0f %.0fx%.0f\n", int(what.size()), what.data(), kind.kind == SCoverKind::BLUR ? "blur" : "pixelate", kind.amount, box.x, box.y,
                              box.w, box.h);
                    g_painted.add(area);
                    return 0;
                }
                break;
            case SCoverKind::TRANSPARENT: break; // and still in the image
        }
        drawBlack(ctx, box, round, roundingPower, area);
        return cover;
    }

    // Whether a window on another plugin's picture blurs a cover below it (see offscreenFor).
    bool tilesMayBlur(const PHLMONITOR& mon, const Vector2D& capturePos, const std::unordered_set<uintptr_t>& revealed) {
        const auto tiles = tilesOn(mon, capturePos, revealed);
        for (size_t i = 0; i < tiles.size(); ++i) {
            const auto& t = tiles[i];
            if (!t.w || t.geo.opaque || t.w->m_ruleApplicator->noBlur().valueOrDefault())
                continue;
            for (size_t k = 0; k < i; ++k)
                if (!tiles[k].w && t.on(tiles[k]) && tiles[k].box.overlaps(t.geo.box))
                    return true;
        }
        return false;
    }

    // Where Hyprland draws a window among the others (renderWorkspaceWindows[Fullscreen]):
    // tiled, floating, and on a workspace with a fullscreen window that window over both, with
    // the floating windows that go over it (allowed there, or fading out under it) on top. The
    // special workspace the same way over the regular one (+4), pinned windows over everything.
    int windowStack(const PHLWINDOW& w) {
        if (windowPinned(w))
            return 8;
        const auto& fsc         = Fullscreen::controller();
        const bool  fsWorkspace = fsc && w->m_workspace && fsc->hasFullscreen(w->m_workspace);
        int         stack       = w->isFloating() ? 1 : 0;
        if (fsWorkspace && fsc->isFullscreen(w))
            stack = 2;
        else if (fsWorkspace && stack == 1 && w->shouldRenderOverFullscreen())
            stack = 3;
        return (w->onSpecialWorkspace() ? 4 : 0) + stack;
    }

    std::optional<SWinGeo> windowGeo(const PHLWINDOW& w, const PHLMONITOR& mon, const Vector2D& capturePos) {
        if (!g_pHyprRenderer->shouldRenderWindow(w, mon) || w->isHidden())
            return std::nullopt;
        const auto  fade = windowFade(w);
        const auto* ws   = w->m_workspace.get();
        // nothing on screen: no workspace, or faded out behind a fullscreen or maximized
        // window (shouldRenderWindow still lets those through while the workspace slides in)
        if (!ws || fade == 0.F)
            return std::nullopt;

        if (!std::isfinite(mon->m_scale) || mon->m_scale <= 0.0)
            return std::nullopt;
        SWinGeo g;
        g.size = w->size(Desktop::View::IGeometric::GEOMETRIC_CURRENT);
        g.pos  = w->position(Desktop::View::IGeometric::GEOMETRIC_CURRENT) + windowRenderOffset(w);
        g.box  = zoomed(mon, CBox{g.pos.x, g.pos.y, std::max(g.size.x, 5.0), std::max(g.size.y, 5.0)}.translate(-mon->m_position).scale(mon->m_scale)).translate(-capturePos);
        if (!std::isfinite(g.box.w) || !std::isfinite(g.box.h) || g.box.w < 1 || g.box.h < 1)
            return std::nullopt;
        const auto& fsc        = Fullscreen::controller();
        const bool  fullscreen = fsc && fsc->isFullscreen(w, Fullscreen::FSMODE_FULLSCREEN);
        const bool  region     = capturePos != Vector2D{};
        g.corner               = fullscreen ? 0 : safeRound(w->presentation().rounding() * mon->m_scale * zoomScale(mon));
        g.round                = region ? 0 : g.corner;
        g.roundingPower        = region || fullscreen ? 2.F : w->presentation().roundingPower();
        g.layer                = windowStack(w);
        // Hyprland's opaque() ignores the layout alpha: a group tab or monocle window that
        // is fading out on a switch would still count as opaque and cut the cover below it
        g.opaque = fade >= 1.F && w->presentation().opaque();
        g.area   = g.box;
        if (w->effects().hasActiveTransformers()) {
            const CBox still{g.pos - mon->m_position, {std::max(g.size.x, 5.0), std::max(g.size.y, 5.0)}};
            const CBox bent = w->effects().transformedExtents(still);
            if (bent != still) {
                g.bent = true;
                g.area = zoomed(mon, bent.copy().scale(mon->m_scale)).translate(-capturePos);
                // its box says nothing about what it hides: it is drawn again over the covers
                // below it, bent as it is (see paintCovers)
                g.opaque = false;
            }
        }
        return g;
    }

    // Hyprland's black boxes are switched off for the frame (see suppressNoScreenShare), so
    // everything without a cover is drawn black here.
    // revealed: hidden surfaces this client sees as they are (see revealFor).
    // left: surfaces with a transparent cover were left out of this frame's image (see
    // CSceneSwap), so nothing goes over them; otherwise they get the black box.
    // image: what Hyprland draws the frame from, for blur and pixelate.
    void paintCovers(Render::CRenderContext& ctx, Screenshare::CScreenshareFrame* frame, const SCaptureClient& client, const std::unordered_set<uintptr_t>& revealed, bool left,
                     const SP<Render::ITexture>& image) {
        if (!frame || !frame->m_session || !g_pHyprRenderer) {
            NSC_TRACE("skip: frame %p session %d renderer %d\n", static_cast<void*>(frame), frame && frame->m_session ? 1 : 0, g_pHyprRenderer ? 1 : 0);
            return;
        }
        const auto mon = ctx.m_data.pMonitor.lock();
        if (!mon) {
            NSC_TRACE("skip: no monitor in render data\n");
            return;
        }

        const auto capturePos  = frame->m_session->m_captureBox.pos();
        const auto captureSize = ctx.m_data.currentFB ? ctx.m_data.currentFB->m_size : ctx.m_data.fbSize;
        const CBox captureRect = captureSize.x >= 1 && captureSize.y >= 1 ? CBox{{}, captureSize} : CBox{};
        const auto now         = std::chrono::steady_clock::now();

        pushSettings();
        syncEpoch();
        nsc_begin_frame();
        bool                                frameEnded = false;
        const Hyprutils::Utils::CScopeGuard endFrameGuard{[&] {
            if (!frameEnded)
                nsc_end_frame();
        }};
        pollCompletedDmaBufTokens();
        drainEvictedBuffers();
        nsc_set_wait_first(frame->m_isFirst);
        // the session is owned by the manager: its weak pointer is only read (see captureClient)
        const uintptr_t session = reinterpret_cast<uintptr_t>(frame->m_session.get());
        // Rebuild this session's covers on this monitor (see SAnimBox), drop those of sessions
        // that don't capture it any more, leave the rest alone: a screenshot from a show_to
        // client draws none of a stream's video covers, and the stream's video would freeze.
        std::erase_if(g_animBoxes, [&](const SAnimBox& a) { return a.mon.expired() || (a.mon.lock() == mon && (a.owner == session || !capturedBy(mon, a.owner))); });
        NSC_TRACE("frame: monitor %s\n", mon->m_name.c_str());

        // What is covered here, for the closing covers (trackClosed) and the hold. Kept for
        // left out surfaces too: their fade-out on close and the hold.
        std::unordered_set<uintptr_t> seen;
        const auto                    remember = [&](uintptr_t key, SLastCover&& last) {
            seen.insert(key);
            if (!g_held.contains(key)) // a held cover keeps the time and rules it had
                g_lastCovers[key] = std::move(last);
        };

        // Windows drawn on top of others: later in Hyprland's stacking (see windowStack), then
        // in list order. The cover of a closing window goes among them where the window was
        // when it closed, then where Hyprland draws its fade-out once that is found: after
        // the windows of the same plane.
        // A cover is only drawn where its window is actually visible, so an opaque window
        // placed over a hidden one stays visible. Layers (bars) are left alone: they are
        // often translucent and we can't tell.
        struct SVisible {
            PHLWINDOW                  w; // none for a closing window's cover
            SWinGeo                    geo;
            std::optional<SRuleValues> rules;        // set for hidden windows and closing covers
            bool                       gone = false; // left out of the image, as if it wasn't there
        };
        std::vector<SVisible> visible;
        for (const auto& w : Desktop::windowState()->windows()) {
            const auto g = w ? windowGeo(w, mon, capturePos) : std::nullopt;
            if (!g)
                continue;
            auto& v = visible.emplace_back(SVisible{.w = w, .geo = *g});
            if (w->m_ruleApplicator && w->m_ruleApplicator->noScreenShare().valueOrDefault()) {
                v.rules = ruleValuesFor(w);
                v.gone  = left && transparentCover(*v.rules);
                remember(reinterpret_cast<uintptr_t>(w.get()),
                         SLastCover{
                             .win           = w,
                             .mon           = mon,
                             .box           = CBox{g->pos, g->size},
                             .rules         = *v.rules,
                             .rounding      = w->presentation().rounding(),
                             .roundingPower = w->presentation().roundingPower(),
                             .stack         = g->layer,
                             .at            = now,
                         });
            }
        }

        // Layers (layer-shell) with no_screen_share: same geometry as Hyprland's black rect,
        // no rounding. Drawn in the layer pass below.
        struct SLayerCover {
            PHLLS       l;
            SRuleValues rules;
            CBox        box;           // capture pixels
            bool        done = false; // drawn (or left out) in the layer pass
        };
        std::unordered_map<uintptr_t, SLayerCover> layerCovers;
        for (const auto& l : Desktop::layerState()->layers()) {
            if (!l || !l->m_ruleApplicator || !l->m_ruleApplicator->noScreenShare().valueOrDefault() || !viewVisible(l) || l->m_monitor.lock() != mon || layerHiddenByFullscreen(l, mon))
                continue;
            const auto pos  = l->position(Desktop::View::IGeometric::GEOMETRIC_CURRENT);
            const auto size = l->size(Desktop::View::IGeometric::GEOMETRIC_CURRENT);
            const auto box  = zoomed(mon, CBox{pos.x, pos.y, std::max(size.x, 5.0), std::max(size.y, 5.0)}.translate(-mon->m_position).scale(mon->m_scale)).translate(-capturePos);
            if (box.w < 1 || box.h < 1)
                continue;
            const auto key   = reinterpret_cast<uintptr_t>(l.get());
            auto       rules = ruleValuesFor(l);
            remember(key,
                     SLastCover{
                         .layer   = l,
                         .isLayer = true,
                         .mon     = mon,
                         .box     = CBox{pos, size},
                         .rules   = rules,
                         .stack   = int(l->m_layer),
                         .at      = now,
                     });
            layerCovers.emplace(key, SLayerCover{.l = l, .rules = std::move(rules), .box = box});
        }

        // Surfaces shown as they are to this client (or held for the others only) are still
        // covered for the other clients: keep their entries, and the time they were last
        // covered, for the closing covers in the others' frames.
        seen.insert(revealed.begin(), revealed.end());
        trackClosed(mon, seen, now);
        const auto closing = closingCovers(mon, capturePos, now, client, left);
        for (const auto& c : closing) {
            if (c.isLayer)
                continue;
            SWinGeo g;
            g.box           = c.box;
            g.area          = c.box;
            g.round         = c.round;
            g.roundingPower = c.roundingPower;
            g.layer         = c.stack;
            visible.push_back(SVisible{.geo = g, .rules = c.rules});
        }

        // o is stacked above me
        const auto isAbove = [&](size_t o, size_t me) {
            const auto& a = visible[o].geo;
            const auto& b = visible[me].geo;
            return o != me && (a.layer > b.layer || (a.layer == b.layer && o > me));
        };
        const auto visibleRegion = [&](size_t i) {
            CRegion region{visible[i].geo.area};
            if (!captureRect.empty())
                region.intersect(0.0, 0.0, captureSize.x, captureSize.y);
            if (region.empty())
                return region;
            // Only opaque windows hide what is below them. Under a translucent one the
            // hidden window would show through, so the cover goes there too and the
            // translucent window is drawn again on top of it (see below).
            for (size_t j = 0; j < visible.size(); ++j)
                if (isAbove(j, i) && visible[j].geo.opaque && !visible[j].gone)
                    subtractRounded(region, visible[j].geo.box, visible[j].geo.corner);
            return region;
        };
        std::vector<std::pair<size_t, CRegion>> drawn; // covers (or black) drawn, per window
        // Another plugin's picture lies over all of them, an open overview: a cover here would
        // lie on top of it. What it shows of hidden windows comes as rects (paintExtraRects).
        const bool overlaid = nsc_overlaid(mon->m_id);

        // bottom to top, as Hyprland stacks them: where two covers overlap, the upper one stays
        std::vector<size_t> order(visible.size());
        std::iota(order.begin(), order.end(), size_t{0});
        std::ranges::stable_sort(order, {}, [&](size_t k) { return visible[k].geo.layer; });

        for (const size_t i : order) {
            if (overlaid || !visible[i].rules || visible[i].gone)
                continue;
            const auto& w     = visible[i].w;
            const auto& rules = *visible[i].rules;
            const auto& geo   = visible[i].geo;
            if (!w) { // a closing window's cover
                const CRegion clip = visibleRegion(i);
                if (clip.empty())
                    continue;
                if (const auto cover = paintCover(ctx, image, "closing window", rules, geo.box, capturePos, geo.round, geo.roundingPower, clip))
                    updateClosingCoverId(rules, cover);
                drawn.emplace_back(i, clip);
                continue;
            }
            const auto pos           = geo.pos;
            const auto size          = geo.size;
            const auto box           = geo.box;
            const int  round         = geo.round;
            const auto roundingPower = geo.roundingPower;

            const CRegion clip = visibleRegion(i);
            if (clip.empty()) {
                NSC_TRACE("window %s: fully under other windows or off capture\n", windowClass(w).c_str());
            }
            if (!w->backend().isX11())
                paintPopupBoxes(ctx, w, pos - windowClientGeometryPos(w), mon, capturePos, captureRect, image, coverKind(rules));
            if (clip.empty())
                continue;
            const std::string what  = g_trace ? "window " + windowClass(w) : std::string{};
            uint64_t          cover = 0;
            // A cover bends with its window: it is painted in a buffer where the window stands
            // and takes the window's way from there. Blur and pixelate are made of the image,
            // which has the window bent already: they go straight over where it is.
            const auto kind   = coverKind(rules).kind;
            const bool effect = kind == SCoverKind::BLUR || kind == SCoverKind::PIXELATE;
            const bool bent   = geo.bent && !effect && drawBent(ctx, w, mon, capturePos, clip, [&](const CBox& canvas) {
                const double zoom      = zoomScale(mon);
                const int    bentRound = (std::isfinite(zoom) && zoom > 0.0) ? safeRound(round / zoom) : round;
                const CBox   at        = CBox{pos.x, pos.y, std::max(size.x, 5.0), std::max(size.y, 5.0)}.translate(-mon->m_position).scale(mon->m_scale).translate(-canvas.pos());
                cover                  = paintCover(ctx, image, what, rules, at, {}, bentRound, roundingPower);
            });
            if (geo.bent && effect)
                cover = paintCover(ctx, image, what, rules, geo.area, capturePos, 0, 2.F, clip);
            else if (!bent)
                cover = paintCover(ctx, image, what, rules, box, capturePos, round, roundingPower, clip);
            // media has the monitor repainted for its new frames (see pumpTick), only over its
            // visible portion so opaque windows on top aren't needlessly re-composited
            if (cover) {
                const CBox full{pos.x, pos.y, size.x, size.y};
                const CBox dmg = geo.bent ? full : visibleDamageBox(mon, capturePos, clip, full);
                if (!dmg.empty())
                    g_animBoxes.push_back({mon, dmg, cover, session});
            }
            drawn.emplace_back(i, clip);
        }

        // Windows above a hidden one, bottom to top: draw them again over the cover, only
        // over covers below them, minus whatever is above them. A translucent window all
        // over them, so what shows through it (blurred, if it blurs) is the cover and never
        // the hidden window. An opaque one only in its rounded corners: a cover below it is
        // cut along its box, corners left in (subtractRounded), and the rounding is drawn
        // again here over the cover there (square in a region capture, see SWinGeo::corner:
        // the corners then show the window, never what was below them). Then its border, the
        // ring around its box, over covers below it there (not for a window that wobbles).
        if (!drawn.empty()) {
            for (const size_t j : order) {
                // Never redraw a hidden window from its real content. This also catches
                // windows that are only translucent for a moment (fading in on open).
                const auto& wj = visible[j].w;
                if (!wj || !wj->m_ruleApplicator || wj->m_ruleApplicator->noScreenShare().valueOrDefault())
                    continue;
                CRegion below; // covers below it, where nothing above it hides them
                for (const auto& [i, clip] : drawn)
                    if (isAbove(j, i))
                        below.add(clip);
                if (below.empty())
                    continue;
                for (size_t k = 0; k < visible.size(); ++k)
                    if (isAbove(k, j) && visible[k].geo.opaque && !visible[k].gone)
                        subtractRounded(below, visible[k].geo.box, visible[k].geo.corner);
                for (const auto& [i, clip] : drawn)
                    if (isAbove(i, j))
                        below.subtract(clip);
                if (below.empty())
                    continue;
                CRegion region{below};
                region.intersect(CRegion{visible[j].geo.area});
                if (!region.empty()) {
                    NSC_TRACE("window %s: redrawn over a cover\n", windowClass(visible[j].w).c_str());
                    const bool bent = visible[j].geo.bent && drawBent(ctx, wj, mon, capturePos, region, [&](const CBox& canvas) {
                        const auto origin = canvas.pos();
                        redrawWindow(ctx, wj, visible[j].geo, CRegion{CBox{{}, canvas.size()}}, mon, capturePos, &origin);
                    });
                    if (!bent)
                        redrawWindow(ctx, wj, visible[j].geo, region, mon, capturePos);
                }
                if (!visible[j].geo.bent)
                    redrawBorder(ctx, wj, visible[j].geo, below, mon);
            }
        }

        // Layers in Hyprland's order: background and bottom, top and overlay, each in its own
        // order, the fade-outs of a level after its layers. A hidden background or bottom
        // layer is covered over its whole area, the windows on it included, the same as
        // Hyprland's own black box. A top or overlay layer goes over everything below it:
        // hidden, its cover does; otherwise it is drawn again over the covers below it, and
        // a cover above it goes over it in turn. The popups of hidden layers get their boxes
        // over all of it, as Hyprland draws them last.
        CRegion coverArea; // every cover so far
        for (const auto& [i, clip] : drawn)
            coverArea.add(clip);
        std::vector<PHLLS> popupsOf;
        const auto coverLayer = [&](SLayerCover& c) {
            c.done = true;
            if (left && transparentCover(c.rules))
                return;
            popupsOf.push_back(c.l);
            if (!captureRect.empty() && !c.box.overlaps(captureRect))
                return;
            CRegion clip{c.box};
            if (!captureRect.empty())
                clip.intersect(0.0, 0.0, captureSize.x, captureSize.y);
            if (clip.empty())
                return;
            const auto        pos  = c.l->position(Desktop::View::IGeometric::GEOMETRIC_CURRENT);
            const auto        size = c.l->size(Desktop::View::IGeometric::GEOMETRIC_CURRENT);
            const std::string what = g_trace ? "layer " + c.l->m_namespace : std::string{};
            if (const auto cover = paintCover(ctx, image, what, c.rules, c.box, capturePos, 0, 2.F, clip)) {
                const CBox full{pos, size};
                const CBox dmg = visibleDamageBox(mon, capturePos, clip, full);
                if (!dmg.empty())
                    g_animBoxes.push_back({mon, dmg, cover, session});
            }
            coverArea.add(clip);
        };
        for (uint32_t level = 0; level < mon->m_layerSurfaceLayers.size(); ++level) {
            for (const auto& ref : mon->m_layerSurfaceLayers[level]) {
                const auto l = ref.lock();
                if (!l || !l->m_ruleApplicator || !viewVisible(l) || l->m_monitor.lock() != mon || layerHiddenByFullscreen(l, mon))
                    continue;
                const auto pos = l->position(Desktop::View::IGeometric::GEOMETRIC_CURRENT);
                if (const auto it = layerCovers.find(reinterpret_cast<uintptr_t>(l.get())); it != layerCovers.end()) {
                    coverLayer(it->second);
                    continue;
                }
                if (level < 2 || l->m_ruleApplicator->noScreenShare().valueOrDefault() || coverArea.empty())
                    continue;
                // what is above windows (bars, launchers, notifications) and was covered
                CRegion region{zoomed(mon, CBox{pos, l->size(Desktop::View::IGeometric::GEOMETRIC_CURRENT)}.translate(-mon->m_position).scale(mon->m_scale)).translate(-capturePos)};
                region.intersect(coverArea);
                if (region.empty())
                    continue;
                NSC_TRACE("layer %s: redrawn over a cover\n", l->m_namespace.c_str());
                redrawLayer(ctx, l, region, mon, capturePos);
            }
            for (const auto& c : closing) {
                if (!c.isLayer || c.stack != int(level))
                    continue;
                if (!captureRect.empty() && !c.box.overlaps(captureRect))
                    continue;
                if (const auto cover = paintCover(ctx, image, "closing layer", c.rules, c.box, capturePos, c.round, c.roundingPower))
                    updateClosingCoverId(c.rules, cover);
                coverArea.add(c.box);
            }
        }
        // not in the monitor's lists (Hyprland doesn't draw it then): on top, just in case
        for (auto& c : layerCovers | std::views::values)
            if (!c.done)
                coverLayer(c);
        for (const auto& l : popupsOf) {
            if (const auto it = layerCovers.find(reinterpret_cast<uintptr_t>(l.get())); it != layerCovers.end())
                paintPopupBoxes(ctx, l, l->position(Desktop::View::IGeometric::GEOMETRIC_CURRENT) - l->m_geometry.pos(), mon, capturePos, captureRect, image,
                                coverKind(it->second.rules));
        }

        paintExtraRects(ctx, mon, capturePos, captureRect, revealed, session);
        nsc_end_frame();
        frameEnded = true;
        pollCompletedDmaBufTokens();
        drainEvictedBuffers();
        // a hold to end (see holdUnhidden), which may have started with nothing captured
        const bool holding = std::ranges::any_of(g_hidden, [](const auto& kv) { return kv.second.since.has_value(); });
        syncPumpAfterFrame(mon, holding);
        armIdleGc(true);
        pruneTextures(now);
        drainNotifications();
    }

} // namespace nsc
