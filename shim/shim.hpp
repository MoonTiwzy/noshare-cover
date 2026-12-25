// noshare-cover's C++ side: the shim between Hyprland and the Rust core (src/), for what
// can't be done without Hyprland's C++ ABI. All media, decoding, clock and lifecycle logic
// is in Rust.
//
//   main.cpp     plugin entry points, the public API for other plugins, event listeners
//   config.cpp   config values, window and layer rule effects, what a surface's rules ask for
//   capture.cpp  the screencast frame hook, who captures, show_to / hide_from, cursor zoom
//   scene.cpp    frames without transparent surfaces, the cursor over covers
//   paint.cpp    covers, blur and pixelate, redrawing what is above them
//   closing.cpp  covers that outlive their surface (closing, hold), the repaint pump
//   hyprctl.cpp  the plugin's fields in `hyprctl clients`
//
// What one file uses from another is declared here; the rest stays inside its file.

#pragma once

#include "../include/noshare_cover.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifndef NSC_VERSION // set by the Makefile for main.cpp from Cargo.toml
#define NSC_VERSION "unknown"
#endif

#include "config/values/ConfigValues.hpp"
#include "desktop/state/Fadeout.hpp"
#include "desktop/view/LayerSurface.hpp"
#include "desktop/view/window/Window.hpp"
#include "desktop/view/window/WindowPresentation.hpp"
#include "output/Monitor.hpp"
#include "render/Context.hpp"
#include "render/Framebuffer.hpp"
#include "render/WindowRenderPresentation.hpp"

namespace Screenshare {
    class CScreenshareFrame;
}

// Hidden: these are the plugin's own symbols, not an API (that is main.cpp's extern "C").
// Only this namespace: Hyprland's inline globals must stay bound to the compositor's copy.
#pragma GCC visibility push(hidden)
namespace nsc {

    inline std::string windowClass(const PHLWINDOW& w) {
        return std::string{w->metadata().appID()};
    }

    // layers and popups, as ScreenshareFrame checks them
    template <class V>
    bool viewVisible(const V& v) {
        return v->mapped() && v->acceptsInput() && v->alphaNonZero();
    }

    // CLayerSurface::isHiddenByFullscreen was added after Hyprland 0.57.0
    template <class L, class M>
    bool layerHiddenByFullscreen(const L& l, const M& mon) {
        if constexpr (requires { l->isHiddenByFullscreen(mon); })
            return l->isHiddenByFullscreen(mon);
        else
            return false;
    }

    // top-left of the client's own geometry inside its surface (popups are relative to it)
    inline Vector2D windowClientGeometryPos(const PHLWINDOW& w) {
        return w->backend().geometry().box.pos();
    }

    // How far Hyprland draws a window from its position: its workspace sliding in or out
    // and, for a floating window that reaches past the monitor's edge, the extra shift
    // that keeps it off the next monitor during that slide (as renderWindow has it).
    inline Vector2D windowRenderOffset(const PHLWINDOW& w) {
        const auto where = w->presentation().renderPresentation();
        return where.workspaceOffset + where.floatingOffset;
    }

    // the layout alpha is how a group hides its inactive tabs
    inline float windowFade(const PHLWINDOW& w) {
        return w->presentation().alphaValue(Desktop::View::WINDOW_ALPHA_FADE) * w->presentation().alphaValue(Desktop::View::WINDOW_ALPHA_FULLSCREEN) *
            w->presentation().alphaValue(Desktop::View::WINDOW_ALPHA_LAYOUT);
    }

    // everything that makes the window translucent as a whole: fade, fullscreen, opacity rules
    inline float windowAlpha(const PHLWINDOW& w) {
        return windowFade(w) * w->presentation().alphaValue(Desktop::View::WINDOW_ALPHA_ACTIVE);
    }

    // Hyprland renders a capture frame only when the monitor repaints, and it
    // repaints only on damage. A video cover doesn't damage anything by itself,
    // so on a static monitor (e.g. while you work on another one) the stream
    // would freeze. While the monitor is being captured, the area of every media
    // cover on it is damaged whenever that cover has a new frame (see pumpTick):
    // the monitor repaints at the cover's frame rate, not at a fixed one. A still
    // cover only when its file was replaced: the same question has the core look at
    // the file, which no capture frame would do on a static monitor.
    // A stream waiting for its next frame counts as capturing (see beingCaptured),
    // not only a recent frame: otherwise a pause in frames would stop the pump and
    // nothing could wake it up again.
    // A box belongs to the capture session whose frame drew it, and stays until that
    // session's next frame on the monitor or until it stops capturing: a client that
    // sees the surface as it is (show_to) draws no cover there, so its frames neither
    // need the box nor may drop it for a stream that still shows the cover.
    struct SAnimBox {
        PHLMONITORREF mon;
        CBox          box;       // global logical coordinates
        uint64_t      cover;     // the core's id of the media drawn there
        uintptr_t     owner = 0; // the capture session it was drawn for (an address, only compared)
    };

    // What stands in for a hidden surface: no_screen_share_cover (or path_cover) is media, or
    // one of the words "transparent" (left out of the capture as if it wasn't there, see
    // CSceneSwap), "blur [size]" or "pixelate [block size]" (its own picture, blurred or
    // pixelated, see drawEffect; sizes in capture pixels).
    struct SCoverKind {
        enum eKind : uint8_t { MEDIA, TRANSPARENT, BLUR, PIXELATE };
        eKind kind   = MEDIA;
        int   amount = 0;
    };

    // The last matching rule wins, same as in Hyprland itself.
    struct SRuleValues {
        std::optional<std::string> path, speed, loop, hold, fps;
        std::optional<std::string> showTo, hideFrom; // per-rule capture client lists, override the global ones
        std::optional<SCoverKind>  kind;             // what path asks for, parsed once with it
    };

    // What the core is asked to play for these rules. size: how large it is drawn, in capture
    // pixels (none: at its own size); the core hands out smaller frames for a small box.
    inline nsc_play_request playRequest(const SRuleValues& rules, const Vector2D& size = {}) {
        const auto px = [](double v) { return std::isfinite(v) ? uint32_t(std::clamp(std::ceil(v), 0.0, 65535.0)) : 0u; };
        return nsc_play_request{
            .rule_path  = rules.path ? rules.path->c_str() : nullptr,
            .rule_speed = rules.speed ? rules.speed->c_str() : nullptr,
            .rule_loop  = rules.loop ? rules.loop->c_str() : nullptr,
            .width      = px(size.x),
            .height     = px(size.y),
            .rule_fps   = rules.fps ? rules.fps->c_str() : nullptr,
        };
    }

    // One capture frame asks for the rules of a hidden surface several times (who may see it,
    // whether it is left out, what covers it and its popups), and every answer is a walk over
    // all rules, each matched against the surface. While this lives the answers are kept.
    // Only for a frame: nothing in it changes what a rule matches.
    class CRuleCache {
      public:
        CRuleCache();
        ~CRuleCache();
        CRuleCache(const CRuleCache&)            = delete;
        CRuleCache& operator=(const CRuleCache&) = delete;
    };

    // Hyprland's own black boxes land in the wrong place under zoom and are drawn over
    // windows stacked above the hidden one, and can't be erased once drawn. While the
    // original renderMonitor runs, no_screen_share is switched off on the highest
    // priority slot (restored exactly right after), and we draw every box ourselves:
    // covers, or plain black where no cover is set.
    struct SSuppressed {
        PHLWINDOWREF        win;
        PHLLSREF            layer;
        std::optional<bool> prev;
    };

    // Closing windows and layers. Hyprland replaces a closed window or layer with a
    // snapshot fade-out (Desktop::fadingOutState()), and no_screen_share doesn't apply
    // to it, so the content shows up in the stream for the whole close animation. We
    // remember everything covered in the last frame; when something disappears, the
    // cover follows its fade-out until the animation ends, then stays for
    // close_hold ms (or the rule's no_screen_share_cover_hold).
    struct SLastCover {
        PHLWINDOWREF                          win;   // set for windows
        PHLLSREF                              layer; // set for layers
        bool                                  isLayer = false;
        PHLMONITORREF                         mon;
        CBox                                  box; // global logical coordinates
        SRuleValues                           rules;
        float                                 rounding      = 0.F;
        float                                 roundingPower = 2.F;
        int                                   stack         = 0; // see SClosing
        std::chrono::steady_clock::time_point at;                // frame it was last covered in
    };

    struct SClosing {
        bool                                                 isLayer = false;
        PHLMONITORREF                                        mon;
        CBox                                                 box; // last known, global logical
        SRuleValues                                          rules;
        float                                                rounding      = 0.F;
        float                                                roundingPower = 2.F;
        bool                                                 held          = false; // closed during its hold, see SHidden
        // where its cover goes among the others: for a layer its layer (background..overlay),
        // for a window where it was stacked when it closed (as SWinGeo::layer counts it, see
        // windowStack), then where its fade-out is drawn once that is found
        int                                                  stack = 0;
        WP<Desktop::IFadeout>                                fade;
        bool                                                 bound = false; // its fade-out was found (and may be gone since: then it ended)
        std::chrono::steady_clock::time_point                bindUntil;     // give up looking for the fade-out after this
        std::optional<std::chrono::steady_clock::time_point> holdUntil; // set once the fade-out is over
    };

    // A hidden window or layer, as Hyprland's rules last had it: told by window.updateRules
    // and layer.updateRules (a rule that matches the title stops matching), or by a capture
    // frame that finds it changed (hyprctl setprop tells nobody). For the hold once it stops
    // being hidden (see holdUnhidden), counted from that moment, not from the last capture
    // frame that covered it: on a still screen that can be long before.
    struct SHidden {
        PHLWINDOWREF                                         win;   // set for windows
        PHLLSREF                                             layer; // set for layers
        SRuleValues                                          rules; // as they were while it was hidden: the rule that hid it may set the hold
        std::optional<std::chrono::steady_clock::time_point> since; // not hidden since then
        bool                                                 repainted = false; // the hold is over and its monitor was repainted once
    };

    // A closing cover to draw in this frame (see closingCovers).
    struct SClosingCover {
        SRuleValues rules;
        CBox        box; // capture pixels
        int         round         = 0;
        float       roundingPower = 2.F;
        bool        isLayer       = false;
        int         stack         = 0; // see SClosing
    };

    // Who a capture client is: its executable, or only the name from /proc/<pid>/comm
    // when the executable can't be read.
    struct SClientId {
        std::string path; // full path of the executable, empty for comm
        std::string name; // basename of path, or comm (first 15 chars, the process sets it itself)
        bool        fromComm = false;
    };

    // The client behind one capture frame, for show_to / hide_from.
    struct SCaptureClient {
        Screenshare::CScreenshareFrame*  frame = nullptr;
        std::string                      globalShow, globalHide;
        mutable std::optional<SClientId> id; // looked up only when some list applies

        // whether it sees a hidden surface with these rules as it is
        bool sees(const SRuleValues& rules) const;
    };

    // A window as it lands in the capture image.
    struct SWinGeo {
        Vector2D pos, size; // global logical, pos includes the workspace render offset
        CBox     box;       // capture pixels
        int      round         = 0; // the rounding its cover or its redraw gets in this capture
        // the rounding it has in the capture image, where it hides what is below it: the same,
        // but a region capture copies the monitor's rounded picture while nothing drawn into
        // it is rounded (Hyprland skips that too for its own boxes there)
        int      corner        = 0;
        float    roundingPower = 2.F;
        int      layer         = 0; // stacking, see windowStack
        bool     opaque        = false;
        // Hyprland bends the window while it moves (decoration:wobble): it isn't in its box
        // then, but somewhere within area (capture pixels, the box otherwise)
        bool     bent = false;
        CBox     area;
        // on another plugin's picture (see paintExtraRects): capture pixels for a logical one of
        // the window, across and down. 0: the window itself
        Vector2D tile;
    };

    // Hidden surfaces on mon with a transparent cover that this client doesn't see (after
    // revealFor and holdUnhidden), and whether one of them is still closing.
    struct STransparentOn {
        std::unordered_set<uintptr_t> keys;
        bool                          closing = false;
    };

    // A monitor capture copies the monitor's mirror image, the frame as it was shown. To
    // leave surfaces out of it, the monitor is drawn again the way Hyprland draws its
    // frame, as a capture scene (m_renderingCapture) in which only those surfaces keep
    // no_screen_share: Hyprland skips them there, with their popups and fade-outs. Every
    // other hidden window is drawn as it is, with its border and shadow, and gets its
    // cover afterwards as usual. The result stands in for the mirror's texture while this
    // lives, so Hyprland's own copy (region, scale, cursor) takes it as it takes the mirror.
    // A software cursor goes into the scene for a capture that asked for the cursor, and for
    // any capture by a client that sees no hidden surface as it is: its picture must not lose
    // the cursor because a transparent surface appeared.
    class CSceneSwap {
      public:
        CSceneSwap(Render::CRenderContext& ctx, const PHLMONITOR& mon, const std::unordered_set<uintptr_t>& left, bool cursor);
        ~CSceneSwap();
        CSceneSwap(const CSceneSwap&)            = delete;
        CSceneSwap& operator=(const CSceneSwap&) = delete;

        bool        drawn() const {
            return !!m_outFB;
        }
        // Restores the mirror's real texture right after original() while keeping m_outFB
        // pinned until paintCovers() finishes reading its texture via `image`.
        void restoreMirror();

      private:
        SP<Render::IFramebuffer> m_mirror;
        SP<Render::ITexture>     m_real;
        SP<Render::IFramebuffer> m_outFB;
    };

    // main.cpp
    extern void* g_handle;
    void         notify(const std::string& msg, float time = 4000);
    // NOSHARE_COVER_DEBUG=<file>: step-by-step trace (for debugging on someone else's machine)
    extern FILE* g_trace;
    void               drainNotifications();

    // config.cpp
    extern SP<Config::Values::CStringValue> g_cfgPath;
    extern SP<Config::Values::CBoolValue>   g_cfgLoop;
    extern SP<Config::Values::CFloatValue>  g_cfgSpeed;
    extern SP<Config::Values::CIntValue>    g_cfgFps;
    extern SP<Config::Values::CStringValue> g_cfgBackend;
    extern SP<Config::Values::CStringValue> g_cfgGpu;
    extern SP<Config::Values::CBoolValue>   g_cfgOptimize;
    extern SP<Config::Values::CStringValue> g_cfgOptimizeCacheDir;
    extern SP<Config::Values::CIntValue>    g_cfgCloseHold;
    extern SP<Config::Values::CStringValue> g_cfgShowTo;
    extern SP<Config::Values::CStringValue> g_cfgHideFrom;
    extern SP<Config::Values::CBoolValue>   g_cfgCursorOverCovers;
    SCoverKind coverKind(std::string_view value);
    SCoverKind coverKind(const SRuleValues& rules);
    bool transparentCover(const SRuleValues& rules);
    SRuleValues ruleValuesFor(const PHLWINDOW& w);
    SRuleValues ruleValuesFor(const PHLLS& l);
    std::chrono::milliseconds holdFor(const SRuleValues& rules);
    void pushSettings();
    bool blurEnabled();
    int  blurSize();
    std::string cfgString(const SP<Config::Values::CStringValue>& cfg);
    void registerConfig();
    void unregisterConfig();

    // capture.cpp
    void                installHooks();
    // Whether captures go through us: not while another plugin holds renderMonitor.
    bool                hooked();
    void                removeHooks();
    void                forgetCaptureClients(); // what was found out about the show_to / hide_from lists (config reload)
    void                onMonitorRemoved(const PHLMONITOR& mon);
    bool                anyBeingCaptured();
    bool                beingCaptured(const PHLMONITOR& mon);
    bool                capturedBy(const PHLMONITOR& mon, uintptr_t session); // by that session (its address, see SAnimBox::owner)
    CBox                zoomed(const PHLMONITOR& mon, const CBox& b);
    double              zoomScale(const PHLMONITOR& mon);
    std::optional<CBox> zoomBox(const PHLMONITOR& mon); // the zoomed monitor image, if zoomed
    std::vector<SSuppressed> suppressNoScreenShare(const std::unordered_set<uintptr_t>& keep = {});
    void                     restoreNoScreenShare(const std::vector<SSuppressed>& suppressed);

    // scene.cpp
    STransparentOn transparentOn(const PHLMONITOR& mon, const Vector2D& capturePos, const Vector2D& captureSize, bool isRegion, const SCaptureClient& client);
    void           cursorOverCovers(Render::CRenderContext& ctx, const PHLMONITOR& mon, const Vector2D& capturePos, bool cursor);

    // paint_media.cpp / paint_border.cpp / paint.cpp
    extern CRegion g_painted;
    int            safeRound(double v, int fallback = 0);
    void           syncEpoch();
    void           pollCompletedDmaBufTokens();
    void           drainEvictedBuffers();
    void           drawBlack(Render::CRenderContext& ctx, const CBox& box, int round = 0, float roundingPower = 2.F, const CRegion& clip = {});
    bool           drawMediaFrame(Render::CRenderContext& ctx, const nsc_frame& f, const CBox& box, int round, float roundingPower, const CRegion& area, std::string_view what);
    bool           drawEffect(Render::CRenderContext& ctx, const SP<Render::ITexture>& image, const SCoverKind& kind, const CBox& box, const Vector2D& capturePos, int round,
                              float roundingPower, const CRegion& clip);
    bool           drawBentImpl(Render::CRenderContext& ctx, const PHLWINDOW& w, const PHLMONITOR& mon, const Vector2D& capturePos, const CRegion& clip,
                                void (*paint)(const CBox&, void*), void* user);
    template <class F>
    inline bool drawBent(Render::CRenderContext& ctx, const PHLWINDOW& w, const PHLMONITOR& mon, const Vector2D& capturePos, const CRegion& clip, const F& paint) {
        return drawBentImpl(
            ctx, w, mon, capturePos, clip, [](const CBox& canvas, void* user) { (*static_cast<const F*>(user))(canvas); },
            const_cast<void*>(static_cast<const void*>(&paint)));
    }
    void           redrawBorder(Render::CRenderContext& ctx, const PHLWINDOW& w, const SWinGeo& geo, const CRegion& clip, const PHLMONITOR& mon);
    void           pruneTextures(std::chrono::steady_clock::time_point now);
    int            windowStack(const PHLWINDOW& w);
    bool tilesMayBlur(const PHLMONITOR& mon, const Vector2D& capturePos, const std::unordered_set<uintptr_t>& revealed);
    std::optional<SWinGeo> windowGeo(const PHLWINDOW& w, const PHLMONITOR& mon, const Vector2D& capturePos);
    uint64_t paintCover(Render::CRenderContext& ctx, const SP<Render::ITexture>& image, std::string_view what, const SRuleValues& rules, const CBox& box, const Vector2D& capturePos,
                        int round, float roundingPower, const CRegion& clip = {});
    void paintCovers(Render::CRenderContext& ctx, Screenshare::CScreenshareFrame* frame, const SCaptureClient& client, const std::unordered_set<uintptr_t>& revealed, bool left,
                     const SP<Render::ITexture>& image);
    void pruneTexturesNow();
    bool hasCachedPaintResources();
    void onCaptureIdle();
    void releasePaint();

    // closing.cpp
    extern std::vector<SAnimBox>                      g_animBoxes;
    extern std::unordered_map<uintptr_t, SLastCover>  g_lastCovers;
    extern std::unordered_set<uintptr_t>              g_held;
    extern std::unordered_map<uintptr_t, SRuleValues> g_heldRules;
    extern std::unordered_map<uintptr_t, SHidden>     g_hidden;
    extern std::vector<SClosing>                      g_closing;
    void trackClosed(const PHLMONITOR& mon, const std::unordered_set<uintptr_t>& seen, std::chrono::steady_clock::time_point now);
    std::vector<SClosingCover> closingCovers(const PHLMONITOR& mon, const Vector2D& capturePos, std::chrono::steady_clock::time_point now, const SCaptureClient& client,
                                             bool left);
    // Keeps the pump going. soon: something new is up (a closing cover, a cover the pump hasn't
    // asked about yet), so it ticks within PUMP_EVERY even when it sleeps longer; otherwise it
    // is only woken if idle.
    void     startPump(bool soon = true);
    void     syncPumpAfterFrame(const PHLMONITOR& mon, bool holding);
    void     updateClosingCoverId(const SRuleValues& rules, uint64_t coverId);
    void     armIdleGc(bool resetGrace = true);
    void     onScreenshareState(bool started);
    void     onWindowClose(const PHLWINDOW& w);
    void     onLayerClose(const PHLLS& l);
    void     onWindowEvent(const PHLWINDOW& w);
    void     onLayerEvent(const PHLLS& l);
    // As a capture frame finds a surface. Its entry, if it has one.
    SHidden* trackHidden(const PHLWINDOW& w, bool hidden, std::chrono::steady_clock::time_point now);
    SHidden* trackHidden(const PHLLS& l, bool hidden, std::chrono::steady_clock::time_point now);
    void     releaseClosing();

    // hyprctl.cpp
    void wrapHyprctl();
    void unwrapHyprctl();

} // namespace nsc
#pragma GCC visibility pop

#define NSC_TRACE(...) \
    do { \
        if (::nsc::g_trace) { \
            std::fprintf(::nsc::g_trace, "[noshare-cover] " __VA_ARGS__); \
            std::fflush(::nsc::g_trace); \
        } \
    } while (0)
