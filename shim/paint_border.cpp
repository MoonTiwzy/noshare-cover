// Redrawing window borders over covers stacked below them.
// Isolated in its own translation unit so Hyprland's CBorderPassElement::SBorderData ->
// CGradientValueData::toString() (which instantiates std::vformat) does not slow down
// compilation of paint.cpp or paint_media.cpp.

#include "shim.hpp"

#include <algorithm>
#include <cmath>

#include "render/Renderer.hpp"
#include "render/decorations/AnimatedDecorationGradient.hpp"
#include "render/decorations/IHyprWindowDecoration.hpp"

#include <hyprutils/utils/ScopeGuard.hpp>

// A window's border is drawn again over a cover below it in the colours it has at that
// moment, which its decoration keeps private. What the header pulls in comes first, so
// `private public` only affects its own class.
#define private public
#include "render/decorations/CHyprBorderDecoration.hpp"
#undef private

namespace nsc {

    // Draw a window's border again (CHyprBorderDecoration::draw: the ring around its box,
    // its colours as they are right now, fading or turning included), limited to clip.
    // Used for windows above a hidden one, after redrawWindow: the cover below went over
    // the ring too, which lies outside the window's box.
    void redrawBorder(Render::CRenderContext& ctx, const PHLWINDOW& w, const SWinGeo& geo, const CRegion& clip, const PHLMONITOR& mon) {
        const auto deco = w->presentation().decoration(DECORATION_BORDER);
        // only Hyprland's own border decoration has this type; plugins may register others
        auto* const border = dynamic_cast<CHyprBorderDecoration*>(deco.get());
        if (!border || border->doesntWantBorders() || geo.box.w < 1 || geo.box.h < 1)
            return;
        if (border->m_assignedGeometry.width < border->m_extents.topLeft.x + 1 || border->m_assignedGeometry.height < border->m_extents.topLeft.y + 1)
            return;
        const int    logical = border->borderSize();
        const double zoom    = zoomScale(mon);
        const double scale   = (std::isfinite(mon->m_scale) && mon->m_scale > 0.0) ? mon->m_scale : 1.0;
        const double pixels  = geo.tile.x > 0 ? geo.tile.x : scale * zoom; // for a logical one
        // renderBorder takes the size in logical pixels and scales it by the monitor;
        // the zoom is ours to add, as for the box
        const int size = safeRound(logical * pixels / scale);
        if (size < 1)
            return;
        CRegion region{clip};
        region.intersect(CRegion{geo.box.copy().expand(std::round(size * scale))});
        if (region.empty())
            return;

        CBorderPassElement::SBorderData data;
        data.box = geo.box;
        // the corners are only rounded where the window is (see SWinGeo::round): the
        // shader finds them by the screen position, which a region capture shifts
        if (geo.round > 0) {
            const double power   = geo.roundingPower;
            const double correct = logical * (M_SQRT2 - 1) * std::max(2.0 - power, 0.0);
            data.round           = geo.round;
            data.outerRound      = safeRound((w->presentation().rounding() + logical - correct) * pixels);
        } else {
            data.round      = 0;
            data.outerRound = 0;
        }
        data.roundingPower = geo.roundingPower;
        data.borderSize    = size;
        data.a             = windowAlpha(w);
        data.window        = w;
        const auto colours = border->m_gradient.renderState();
        data.grad1         = colours.current;
        if (colours.transitioning) {
            data.hasGrad2 = true;
            data.grad1    = colours.previous;
            data.grad2    = colours.current;
            data.lerp     = colours.progress;
        }

        // the border is drawn within the frame's damage, not the region it is given
        auto&                               damage = ctx.m_data.damage;
        const Hyprutils::Utils::CScopeGuard restore{[&, saved = damage] { damage = saved; }};
        damage = region;
        NSC_TRACE("window %s: border drawn again over a cover\n", windowClass(w).c_str());
        g_pHyprRenderer->draw(ctx, data, region);
    }

} // namespace nsc
