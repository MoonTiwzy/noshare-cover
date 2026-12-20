// Covers that outlive what they cover: closing windows and layers, surfaces that just
// stopped being hidden; and the pump that keeps animated and closing covers repainted.

#include "shim.hpp"
#include "paint_nv12.hpp"

#include <algorithm>
#include <array>
#include <ranges>
#include <utility>

#include "desktop/state/FadingOutState.hpp"
#include "managers/eventLoop/EventLoopManager.hpp"
#include "managers/eventLoop/EventLoopTimer.hpp"
#include "render/Renderer.hpp"
#if __has_include("state/MonitorState.hpp")
#include "state/MonitorState.hpp"
#endif

namespace nsc {

    namespace {

        SP<CEventLoopTimer> g_pump;
        SP<CEventLoopTimer> g_idleGc;
        bool                g_idleForced = false;
        int                 g_zeroStreak = 0;
        constexpr auto    PUMP_EVERY      = std::chrono::milliseconds(16);
        constexpr auto    PUMP_READY_NOW  = std::chrono::microseconds(500);
        // Active video keepalive (900ms) is clamped inside the core's VideoSource::next_frame_in;
        // stills return ~1000ms for file-replacement checks, so the pump wakes at 1 Hz, not 4 Hz.
        constexpr int64_t PUMP_LONGEST_US = 2000000;
        constexpr auto    IDLE_GC_GRACE    = std::chrono::seconds(2);
        constexpr auto    IDLE_GC_REAP     = std::chrono::milliseconds(50);
        constexpr auto    FADE_BIND_WINDOW = std::chrono::milliseconds(150);

        // Something last covered longer ago than this gets a closing cover only if its
        // fade-out is found (see trackClosed).
        constexpr auto   STALE_COVER = std::chrono::seconds(1);
        constexpr size_t MAX_CLOSING = 64;

        // Remember cover ids for closing media surfaces (keyed by rule tuple) so pumpTick
        // queries nsc_next_frame_us instead of damaging static still covers at 60 Hz during hold.
        std::unordered_map<std::string, uint64_t> g_closingCoverIds;

        std::string rulesKey(const SRuleValues& r) {
            std::string k;
            if (r.path)
                k += *r.path;
            k.push_back('\0');
            if (r.speed)
                k += *r.speed;
            k.push_back('\0');
            if (r.loop)
                k += *r.loop;
            k.push_back('\0');
            if (r.fps)
                k += *r.fps;
            return k;
        }

        void rememberClosingCover(const PHLMONITOR& mon, const CBox& box, const SRuleValues& rules) {
            if (!mon || coverKind(rules).kind != SCoverKind::MEDIA)
                return;
            uint64_t bestCover = 0;
            double   bestDist  = 1e18;
            const auto center  = box.middle();
            for (const auto& a : g_animBoxes) {
                if (!a.cover || a.mon.lock() != mon)
                    continue;
                if (!a.box.overlaps(box))
                    continue;
                const double d = a.box.middle().distance(center);
                if (d < bestDist) {
                    bestDist  = d;
                    bestCover = a.cover;
                }
            }
            if (bestCover) {
                if (g_closingCoverIds.size() >= MAX_CLOSING)
                    g_closingCoverIds.clear();
                g_closingCoverIds[rulesKey(rules)] = bestCover;
            }
        }

        bool isStillPath(const SRuleValues& rules) {
            const std::string p = rules.path ? *rules.path : cfgString(g_cfgPath);
            const auto        dot = p.rfind('.');
            if (dot == std::string::npos)
                return false;
            std::string ext = p.substr(dot);
            for (char& ch : ext)
                if (ch >= 'A' && ch <= 'Z')
                    ch = static_cast<char>(ch + ('a' - 'A'));
            return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".webp" || ext == ".bmp";
        }

        void pushClosing(SClosing&& c) {
            if (g_closing.size() >= MAX_CLOSING)
                g_closing.erase(g_closing.begin());
            g_closing.push_back(std::move(c));
        }

        bool isWindowFade(const SP<Desktop::IFadeout>& f) {
            const auto plane = f->plane();
            return plane == Desktop::FADEOUT_PLANE_WINDOW_TILED || plane == Desktop::FADEOUT_PLANE_WINDOW_FLOATING ||
                plane == Desktop::FADEOUT_PLANE_WINDOW_OVER_FULLSCREEN || plane == Desktop::FADEOUT_PLANE_WINDOW_PINNED;
        }

        bool isLayerFade(const SP<Desktop::IFadeout>& f) {
            const auto plane = f->plane();
            return plane == Desktop::FADEOUT_PLANE_LAYER_BACKGROUND || plane == Desktop::FADEOUT_PLANE_LAYER_BOTTOM || plane == Desktop::FADEOUT_PLANE_LAYER_TOP ||
                plane == Desktop::FADEOUT_PLANE_LAYER_OVERLAY;
        }

        // The fade-out Hyprland created for a closed window or layer: one of the same kind
        // on the same monitor, not taken by another closing cover, nearest to where it was.
        // The match is fuzzy: IFadeout doesn't keep its source, so this goes by plane and
        // geometry and can pick the fade-out of something else that closed nearby (e.g. for
        // a layer that went invisible without layer.closed), and then the cover follows the
        // wrong fade-out. Hyprland marks the fade-out of a hidden surface as such, and those
        // come first: the nearest fade-out of a window that isn't hidden is taken only when
        // there is no such one. A closing window leaves fullscreen and its group while still
        // mapped, after window.close (where its cover starts) and before its fade-out is
        // made, and its rules are matched again then: one that depends on fullscreen or the
        // group can stop matching, and the fade-out is not marked. (Focus can't do it: the
        // window is unmapped by the time focus moves on, and an unmapped window's rules
        // aren't matched again.) A surface closed during its hold (see holdUnhidden) wasn't
        // hidden any more by then: for it the other way round.
        SP<Desktop::IFadeout> findFadeFor(const SClosing& c, const PHLMONITOR& mon) {
            const auto& state = Desktop::fadingOutState();
            if (!state)
                return nullptr;
            SP<Desktop::IFadeout> best, other;
            const double          range    = std::max(c.box.w, c.box.h);
            double                bestDist = range, otherDist = range;
            const auto            center   = c.box.middle();
            for (const auto& f : state->fadeouts()) {
                if (!f || f->done() || !(c.isLayer ? isLayerFade(f) : isWindowFade(f)) || f->monitor().lock() != mon)
                    continue;
                if (std::ranges::any_of(g_closing, [&](const SClosing& o) { return o.fade.lock() == f; }))
                    continue;
                const double d = f->geometricBox(Desktop::View::IGeometric::GEOMETRIC_CURRENT).middle().distance(center);
                if (f->source().noScreenShare != c.held) {
                    if (d <= bestDist) {
                        best     = f;
                        bestDist = d;
                    }
                } else if (d <= otherDist) {
                    other     = f;
                    otherDist = d;
                }
            }
            return best ? best : other;
        }

        // Where Hyprland draws a window's fade-out among the windows, as SWinGeo::layer counts
        // them: after the live windows of its plane (renderWorkspaceWindows[Fullscreen]), the
        // special workspace's over the regular one.
        int fadeStack(const SP<Desktop::IFadeout>& f) {
            if (f->source().pinned || f->plane() == Desktop::FADEOUT_PLANE_WINDOW_PINNED)
                return 8;
            const auto ws   = f->workspace().lock();
            const int  base = ws && ws->type() == Workspace::eWorkspaceType::SPECIAL ? 4 : 0;
            switch (f->plane()) {
                case Desktop::FADEOUT_PLANE_WINDOW_TILED: return base;
                case Desktop::FADEOUT_PLANE_WINDOW_OVER_FULLSCREEN: return base + 3;
                default: return base + 1; // floating
            }
        }

        // A fade-out found for c, and where c's cover goes with it (until then: where the
        // window was when it closed).
        void bindFade(SClosing& c, const SP<Desktop::IFadeout>& f) {
            c.fade  = f;
            c.bound = !!f;
            if (f && !c.isLayer)
                c.stack = fadeStack(f);
        }

        // Hyprland emits window.close / layer.closed from unmap, while the window or layer
        // still has its geometry and rules and before its fade-out exists. Starting the
        // closing cover here doesn't depend on the stream sending frames (a static screen
        // sends none, and the frame-based tracking above then only has old data).
        // stack: see SClosing
        void startClosing(bool isLayer, uintptr_t key, const PHLMONITOR& mon, const CBox& box, SRuleValues&& rules, float rounding, float roundingPower, bool held, int stack) {
            if (!beingCaptured(mon))
                return;
            g_lastCovers.erase(key); // don't start it a second time from the next frame
            rememberClosingCover(mon, box, rules);
            pushClosing(SClosing{
                .isLayer       = isLayer,
                .mon           = mon,
                .box           = box,
                .rules         = std::move(rules),
                .rounding      = rounding,
                .roundingPower = roundingPower,
                .held          = held,
                .stack         = stack,
                .bindUntil     = std::chrono::steady_clock::now() + FADE_BIND_WINDOW,
            });
            NSC_TRACE("%s close event: cover kept at %.0f,%.0f %.0fx%.0f\n", isLayer ? "layer" : "window", box.x, box.y, box.w, box.h);
            startPump();
        }

        // Warm up a cover asynchronously only while at least one monitor is being captured
        // (avoids opening decoders/threads/VRAM at boot or idle; single-shot captures rely on
        // the core's wait_first path on frame->m_isFirst). Never pass (0, 0) so cold-open
        // scales to the display/monitor size instead of native 4K.
        void prewarm(const SRuleValues& rules, const Vector2D& size = {}, const PHLMONITOR& mon = nullptr) {
            if (!anyBeingCaptured() || coverKind(rules).kind != SCoverKind::MEDIA)
                return;
            Vector2D px = size;
            if ((px.x < 1 || px.y < 1) && mon)
                px = mon->m_transformedSize;
#if __has_include("state/MonitorState.hpp")
            if ((px.x < 1 || px.y < 1) && State::monitorState()) {
                for (const auto& m : State::monitorState()->monitors()) {
                    if (m && beingCaptured(m)) {
                        px.x = std::max(px.x, m->m_transformedSize.x);
                        px.y = std::max(px.y, m->m_transformedSize.y);
                    }
                }
                if (px.x < 1 || px.y < 1) {
                    for (const auto& m : State::monitorState()->monitors()) {
                        if (m) {
                            px.x = std::max(px.x, m->m_transformedSize.x);
                            px.y = std::max(px.y, m->m_transformedSize.y);
                        }
                    }
                }
            }
#endif
            if ((px.x < 1 || px.y < 1) && g_pHyprRenderer) {
                if (const auto m = g_pHyprRenderer->m_mostHzMonitor.lock())
                    px = m->m_transformedSize;
            }
            if (px.x < 1 || px.y < 1)
                px = {1920.0, 1080.0};
            pushSettings();
            const auto req = playRequest(rules, px);
            nsc_prewarm(&req);
            armIdleGc(true);
        }

        // A surface's entry in g_hidden, if it is this surface's (a new one may get the address
        // of one that is gone).
        template <class V>
        SHidden* hiddenEntry(const V& v) {
            const auto it = g_hidden.find(reinterpret_cast<uintptr_t>(v.get()));
            if (it == g_hidden.end())
                return nullptr;
            if constexpr (std::is_same_v<V, PHLWINDOW>)
                return it->second.win.lock() == v ? &it->second : nullptr;
            else
                return it->second.layer.lock() == v ? &it->second : nullptr;
        }

        // The surface's entry, still within its hold (see holdUnhidden), by address.
        const SHidden* inHold(uintptr_t key, std::chrono::steady_clock::time_point now) {
            const auto it = g_hidden.find(key);
            return it != g_hidden.end() && it->second.since && now - *it->second.since < holdFor(it->second.rules) ? &it->second : nullptr;
        }

        void forgetGone() {
            const auto now = std::chrono::steady_clock::now();
            std::erase_if(g_hidden, [&](const auto& kv) {
                const auto& h = kv.second;
                if (h.win.expired() && h.layer.expired())
                    return true;
                if (h.since && now - *h.since >= holdFor(h.rules)) {
                    const auto w   = h.win.lock();
                    const auto l   = h.layer.lock();
                    const auto mon = w ? w->m_monitor.lock() : (l ? l->m_monitor.lock() : nullptr);
                    if (!beingCaptured(mon))
                        return true;
                }
                return false;
            });
        }

        template <class V>
        SHidden* track(const V& v, bool hidden, std::chrono::steady_clock::time_point now, const SRuleValues* precomputed = nullptr) {
            const auto key   = reinterpret_cast<uintptr_t>(v.get());
            auto*      entry = hiddenEntry(v);
            if (!entry)
                g_hidden.erase(key); // whatever had this address before
            if (hidden) {
                SHidden h{.rules = precomputed ? *precomputed : ruleValuesFor(v)};
                if constexpr (std::is_same_v<V, PHLWINDOW>)
                    h.win = v;
                else
                    h.layer = v;
                return &(g_hidden[key] = std::move(h));
            }
            if (!entry || entry->since)
                return entry;
            entry->since = now;
            NSC_TRACE("%s: not hidden any more, its cover held for %lld ms\n", std::is_same_v<V, PHLWINDOW> ? "window" : "layer",
                      static_cast<long long>(holdFor(entry->rules).count()));
            startPump(); // to repaint it once the hold is over
            return entry;
        }

        void idleGcTick(SP<CEventLoopTimer> self, void*) {
            try {
                forgetGone();
                if (anyBeingCaptured()) {
                    g_idleForced       = false;
                    const bool pending = nsc_gc(false);
                    pruneTexturesNow();
                    if (pending || hasCachedPaintResources())
                        self->updateTimeout(IDLE_GC_GRACE);
                    else
                        self->updateTimeout(std::nullopt);
                    return;
                }
                bool pending = false;
                if (!g_idleForced) {
                    // Nothing is capturing: clear all shim GPU caches and force-evict all core covers.
                    // Keep g_lastCovers intact (only drop expired refs) so single-shot closing
                    // fade-outs can still bind after >0.5s idle.
                    std::erase_if(g_lastCovers, [](const auto& kv) { return kv.second.isLayer ? kv.second.layer.expired() : kv.second.win.expired(); });
                    onCaptureIdle();
                    forgetCaptureClients();
                    pending      = nsc_gc(true);
                    g_idleForced = pending;
                } else {
                    pending      = nsc_gc(false);
                    g_idleForced = pending;
                }
                if (pending) {
                    self->updateTimeout(IDLE_GC_REAP);
                    return;
                }
                NSC_TRACE("idle gc: all covers and GPU caches released\n");
                self->updateTimeout(std::nullopt);
            } catch (...) {
                NSC_TRACE("idle gc: exception caught\n");
                self->updateTimeout(std::nullopt);
            }
        }

        void stopIdleGc() {
            g_idleForced = false;
            if (!g_idleGc)
                return;
            g_idleGc->cancel();
            if (g_pEventLoopManager)
                g_pEventLoopManager->removeTimer(g_idleGc);
            g_idleGc.reset();
        }

        void pumpTick(SP<CEventLoopTimer> self, void*) {
            try {
                // Retire completed GPU DMA-BUF / OPAQUE_FD GLsync tokens before damaging
                // or waking the decoder for the next frame so ring slots return early.
                if (nv12::hasPendingTokens())
                    pollCompletedDmaBufTokens();
                // us until there is something to repaint again: 0 = there was now, -1 = never
                int64_t    waitUs = -1;
                const auto sooner = [&](int64_t us) { waitUs = waitUs < 0 ? us : std::min(waitUs, us); };
                const auto shared = [](const PHLMONITORREF& ref) { return beingCaptured(ref.lock()); };
                if (g_pHyprRenderer) {
                    struct SCapEntry {
                        MONITORID mon;
                        uintptr_t owner;
                        bool      live;
                    };
                    std::vector<SCapEntry> capCache;
                    const auto             isCapturedBy = [&](const PHLMONITOR& m, uintptr_t owner) {
                        if (!m)
                            return false;
                        for (const auto& e : capCache)
                            if (e.mon == m->m_id && e.owner == owner)
                                return e.live;
                        const bool live = capturedBy(m, owner);
                        capCache.push_back({m->m_id, owner, live});
                        return live;
                    };
                    std::vector<std::pair<uint64_t, int64_t>> coverUsCache;
                    const auto                                nextUs = [&](uint64_t id) {
                        for (const auto& [cid, us] : coverUsCache)
                            if (cid == id)
                                return us;
                        const int64_t us = nsc_next_frame_us(id);
                        coverUsCache.emplace_back(id, us);
                        return us;
                    };

                    // A cover's area is repainted when the cover has a new frame, so a 24 fps video
                    // has the monitor render 24 times a second, and a still not at all (only when its
                    // file was replaced). Deduped per (mon, owner) and per cover id for this tick.
                    for (auto it = g_animBoxes.begin(); it != g_animBoxes.end();) {
                        const auto m = it->mon.lock();
                        if (!isCapturedBy(m, it->owner)) {
                            it = g_animBoxes.erase(it);
                            continue;
                        }
                        const int64_t us = nextUs(it->cover);
                        if (us < 0) {
                            it = g_animBoxes.erase(it);
                            continue;
                        }
                        if (us == 0)
                            g_pHyprRenderer->damageBox(it->box);
                        sooner(us);
                        ++it;
                    }
                    // Closing covers: expire unbound entries past bindUntil + holdFor even if
                    // closingCovers() is not running (DPMS off, session lock, region capture);
                    // sleep during hold for non-media and static still covers instead of 60 Hz.
                    const auto now = std::chrono::steady_clock::now();
                    for (auto& c : g_closing) {
                        if (!shared(c.mon))
                            continue;
                        if (!c.holdUntil) {
                            const auto fade = c.fade.lock();
                            if ((!fade || fade->done()) && (c.bound || now >= c.bindUntil))
                                c.holdUntil = (c.bound ? now : c.bindUntil) + holdFor(c.rules);
                        }
                        if (c.holdUntil && now < *c.holdUntil) {
                            const int64_t leftUs = std::max<int64_t>(1000, std::chrono::ceil<std::chrono::microseconds>(*c.holdUntil - now).count());
                            if (coverKind(c.rules).kind != SCoverKind::MEDIA) {
                                sooner(leftUs);
                                continue;
                            }
                            if (const auto it = g_closingCoverIds.find(rulesKey(c.rules)); it != g_closingCoverIds.end()) {
                                const int64_t us = nextUs(it->second);
                                if (us < 0) {
                                    // Failed/dead cover: never spin at 60 Hz during hold; wait for expiry.
                                    sooner(leftUs);
                                    continue;
                                }
                                if (us > 0) {
                                    sooner(std::min(us, leftUs));
                                    continue;
                                }
                                g_pHyprRenderer->damageBox(c.box);
                                sooner(0);
                                continue;
                            }
                            if (isStillPath(c.rules)) {
                                sooner(leftUs);
                                continue;
                            }
                        }
                        g_pHyprRenderer->damageBox(c.box);
                        sooner(0);
                    }
                    std::erase_if(g_closing, [&](const SClosing& c) { return !shared(c.mon) || (c.holdUntil && now >= *c.holdUntil); });
                    if (g_closing.empty())
                        g_closingCoverIds.clear();
                    // Surfaces that stopped being hidden: repainted once their hold is over, or a
                    // still monitor would keep their cover in the stream until something else
                    // repaints it; twice, like a closing cover, for a client that asks for its
                    // next frame only after the first one. A surface hidden again has no end of a
                    // hold any more.
                    for (auto it = g_hidden.begin(); it != g_hidden.end();) {
                        auto&      h = it->second;
                        const auto w = h.win.lock();
                        const auto l = h.layer.lock();
                        if (!w && !l) {
                            it = g_hidden.erase(it);
                            continue;
                        }
                        if (!h.since) {
                            ++it;
                            continue;
                        }
                        const auto mon      = w ? w->m_monitor.lock() : l->m_monitor.lock();
                        const bool captured = beingCaptured(mon);
                        const auto end      = *h.since + holdFor(h.rules);
                        if (now < end) {
                            if (captured)
                                sooner(std::max<int64_t>(1000, std::chrono::ceil<std::chrono::microseconds>(end - now).count()));
                            ++it;
                            continue;
                        }
                        if (captured) {
                            if (!h.repainted)
                                NSC_TRACE("pump: hold over, %s repainted\n", w ? "window" : "layer");
                            g_pHyprRenderer->damageMonitor(mon);
                            if (w)
                                g_pHyprRenderer->damageWindow(w, true); // where it reaches past its monitor
                            sooner(0);
                        }
                        if (captured && !std::exchange(h.repainted, true)) {
                            ++it;
                            continue;
                        }
                        it = g_hidden.erase(it);
                    }
                }
                if (waitUs < 0) {
                    NSC_TRACE("pump: idle, nothing to repaint or nothing captured\n");
                    g_animBoxes.clear();
                    g_closing.clear();
                    g_closingCoverIds.clear();
                    g_zeroStreak = 0;
                    self->updateTimeout(std::nullopt); // sharing stopped, go idle
                    if (!anyBeingCaptured())
                        armIdleGc(false);
                    return;
                }
                // A frame stays ready until a capture takes it. During active playback
                // syncPumpAfterFrame resets g_zeroStreak and schedules the true next-frame
                // delay; if no capture frame consumes a ready tick (stalled/paused client),
                // back off 16 -> 33 -> 50 ms instead of hammering unconditionally at 62.5 Hz.
                if (waitUs == 0) {
                    constexpr std::array<std::chrono::milliseconds, 3> BACKOFF = {
                        PUMP_EVERY,
                        std::chrono::milliseconds(33),
                        std::chrono::milliseconds(50),
                    };
                    const size_t idx = std::min<size_t>(static_cast<size_t>(g_zeroStreak), BACKOFF.size() - 1);
                    ++g_zeroStreak;
                    self->updateTimeout(BACKOFF[idx]);
                } else {
                    g_zeroStreak = 0;
                    self->updateTimeout(std::chrono::microseconds(std::min(waitUs, PUMP_LONGEST_US)));
                }
            } catch (...) {
                NSC_TRACE("pump: exception caught\n");
                self->updateTimeout(std::nullopt);
            }
        }

        void stopPump() {
            if (!g_pump)
                return;
            g_pump->cancel();
            if (g_pEventLoopManager)
                g_pEventLoopManager->removeTimer(g_pump);
            g_pump.reset();
        }

    } // namespace

    std::vector<SAnimBox>                     g_animBoxes;
    std::unordered_map<uintptr_t, SLastCover> g_lastCovers;
    std::vector<SClosing>                     g_closing;
    // Surfaces kept covered for a moment after they stopped being hidden (see holdUnhidden),
    // with the rules they had while hidden. Valid only during one capture frame.
    std::unordered_set<uintptr_t>              g_held;
    std::unordered_map<uintptr_t, SRuleValues> g_heldRules;
    std::unordered_map<uintptr_t, SHidden>     g_hidden;

    // Covered windows and layers of this monitor that disappeared since the last frame:
    // closed ones get a closing cover, moved or hidden ones are just forgotten.
    void trackClosed(const PHLMONITOR& mon, const std::unordered_set<uintptr_t>& seen, std::chrono::steady_clock::time_point now) {
        for (auto it = g_lastCovers.begin(); it != g_lastCovers.end();) {
            const auto& last = it->second;
            const auto  m    = last.mon.lock();
            if (m && m != mon) {
                ++it;
                continue;
            }
            if (m && seen.contains(it->first)) {
                ++it;
                continue;
            }
            bool gone = false;
            if (last.isLayer) {
                const auto l = last.layer.lock();
                gone         = !l || !viewVisible(l);
            } else {
                const auto w = last.win.lock();
                gone         = !w || !w->mapped();
            }
            if (m && gone) {
                SClosing c{
                    .isLayer       = last.isLayer,
                    .mon           = mon,
                    .box           = last.box,
                    .rules         = last.rules,
                    .rounding      = last.rounding,
                    .roundingPower = last.roundingPower,
                    .held          = inHold(it->first, now) != nullptr,
                    .stack         = last.stack,
                    .bindUntil     = now + FADE_BIND_WINDOW,
                };
                // The stream may have had no frames for a while (static screen), so an old
                // entry can still be something closed just now. Keep it only if its fade-out
                // is running; otherwise it closed long ago and there's nothing to hide.
                const bool fresh = now - last.at < STALE_COVER;
                if (!fresh)
                    bindFade(c, findFadeFor(c, mon));
                if (fresh || c.bound) {
                    rememberClosingCover(mon, c.box, c.rules);
                    pushClosing(std::move(c));
                    NSC_TRACE("%s closed: cover kept at %.0f,%.0f %.0fx%.0f\n", last.isLayer ? "layer" : "window", last.box.x, last.box.y, last.box.w, last.box.h);
                    startPump();
                }
            }
            it = g_lastCovers.erase(it);
        }
    }

    // A window that closes during its hold (see holdUnhidden) gets a closing cover too, with
    // the rules it had while hidden: its fade-out is a picture of what the hold covers.
    void onWindowClose(const PHLWINDOW& w) {
        if (!w || !w->m_ruleApplicator)
            return;
        const bool hidden = w->m_ruleApplicator->noScreenShare().valueOrDefault();
        const auto key    = reinterpret_cast<uintptr_t>(w.get());
        const auto held   = hidden ? nullptr : inHold(key, std::chrono::steady_clock::now());
        if (!hidden && (!held || held->win.lock() != w))
            return;
        const auto pos  = w->position(Desktop::View::IGeometric::GEOMETRIC_CURRENT) + windowRenderOffset(w);
        const auto size = w->size(Desktop::View::IGeometric::GEOMETRIC_CURRENT);
        // Where it is stacked now, for as long as its fade-out isn't found: with animations off,
        // or the noanim rule, Hyprland makes none (or one that is over at once), and over every
        // window the cover would hide the windows above it for the whole hold.
        startClosing(false, key, w->m_monitor.lock(), CBox{pos, size}, hidden ? ruleValuesFor(w) : SRuleValues{held->rules}, w->presentation().rounding(),
                     w->presentation().roundingPower(), !hidden, windowStack(w));
    }

    void onWindowEvent(const PHLWINDOW& w) {
        forgetGone();
        if (!w || !w->m_ruleApplicator)
            return;
        const bool                 hidden = w->m_ruleApplicator->noScreenShare().valueOrDefault();
        std::optional<SRuleValues> rules;
        if (hidden) {
            rules          = ruleValuesFor(w);
            const auto mon = w->m_monitor.lock();
            if (mon && beingCaptured(mon) && g_pHyprRenderer && g_pHyprRenderer->shouldRenderWindow(w, mon) && !w->isHidden() && windowFade(w) > 0.F) {
                Vector2D px{};
                if (w->mapped()) {
                    const auto sz = w->size(Desktop::View::IGeometric::GEOMETRIC_CURRENT);
                    if (sz.x >= 1 && sz.y >= 1)
                        px = sz * mon->m_scale * zoomScale(mon);
                }
                prewarm(*rules, px, mon);
            }
        }
        if (w->mapped())
            track(w, hidden, std::chrono::steady_clock::now(), rules ? &*rules : nullptr);
    }

    void onLayerEvent(const PHLLS& l) {
        forgetGone();
        if (!l || !l->m_ruleApplicator)
            return;
        const bool                 hidden = l->m_ruleApplicator->noScreenShare().valueOrDefault();
        std::optional<SRuleValues> rules;
        if (hidden) {
            rules          = ruleValuesFor(l);
            const auto mon = l->m_monitor.lock();
            if (mon && beingCaptured(mon) && viewVisible(l) && !layerHiddenByFullscreen(l, mon)) {
                Vector2D   px{};
                const auto sz = l->size(Desktop::View::IGeometric::GEOMETRIC_CURRENT);
                if (sz.x >= 1 && sz.y >= 1)
                    px = sz * mon->m_scale * zoomScale(mon);
                prewarm(*rules, px, mon);
            }
        }
        track(l, hidden, std::chrono::steady_clock::now(), rules ? &*rules : nullptr);
    }

    void onLayerClose(const PHLLS& l) {
        if (!l || !l->m_ruleApplicator)
            return;
        const bool hidden = l->m_ruleApplicator->noScreenShare().valueOrDefault();
        const auto key    = reinterpret_cast<uintptr_t>(l.get());
        const auto held   = hidden ? nullptr : inHold(key, std::chrono::steady_clock::now());
        if (!hidden && (!held || held->layer.lock() != l))
            return;
        const auto pos  = l->position(Desktop::View::IGeometric::GEOMETRIC_CURRENT);
        const auto size = l->size(Desktop::View::IGeometric::GEOMETRIC_CURRENT);
        startClosing(true, key, l->m_monitor.lock(), CBox{pos, size}, hidden ? ruleValuesFor(l) : SRuleValues{held->rules}, 0.F, 2.F, !hidden, int(l->m_layer));
    }

    SHidden* trackHidden(const PHLWINDOW& w, bool hidden, std::chrono::steady_clock::time_point now) {
        return w ? track(w, hidden, now) : nullptr;
    }

    SHidden* trackHidden(const PHLLS& l, bool hidden, std::chrono::steady_clock::time_point now) {
        return l ? track(l, hidden, now) : nullptr;
    }

    // The closing covers of mon to draw in this frame (paintCovers puts each where the surface
    // was stacked, then where Hyprland stacks its fade-out, see SClosing::stack). Clients that
    // may see the surface (show_to / hide_from) get none:
    // they see its fade-out as it is.
    // left: transparent surfaces were left out of this frame, their fade-outs too.
    std::vector<SClosingCover> closingCovers(const PHLMONITOR& mon, const Vector2D& capturePos, std::chrono::steady_clock::time_point now, const SCaptureClient& client,
                                             bool left) {
        std::vector<SClosingCover> out;
        for (auto& c : g_closing) {
            if (c.mon.lock() != mon)
                continue;
            if (!c.holdUntil) {
                auto fade = c.fade.lock();
                // once found, never looked for again: a fade-out that is gone has ended, and
                // another one nearby is someone else's
                if (!fade && !c.bound && now < c.bindUntil) {
                    fade = findFadeFor(c, mon);
                    bindFade(c, fade);
                }
                if (fade && !fade->done())
                    c.box = fade->geometricBox(Desktop::View::IGeometric::GEOMETRIC_CURRENT);
                else if (c.bound || now >= c.bindUntil)
                    // Without a fade-out the hold starts when the search for one ends, right
                    // after the close, not at the next frame: with single shots (nothing
                    // renders in between) that can be seconds later. A fade-out that ended
                    // counts from now, also when Hyprland has dropped it already (it does at
                    // its next tick, often before the next capture frame): a late extra cover
                    // when no frame came for a while, never a missing one. From the end of
                    // the search instead, a close animation longer than it lost the hold.
                    c.holdUntil = (c.bound ? now : c.bindUntil) + holdFor(c.rules);
            }
            if (c.holdUntil && now >= *c.holdUntil)
                continue; // the pump drops it and repaints
            if (client.sees(c.rules))
                continue;
            if (left && transparentCover(c.rules))
                continue;

            const auto box =
                zoomed(mon, CBox{c.box.x, c.box.y, std::max(c.box.w, 5.0), std::max(c.box.h, 5.0)}.translate(-mon->m_position).scale(mon->m_scale)).translate(-capturePos);
            if (box.w < 1 || box.h < 1)
                continue;
            const int round = capturePos != Vector2D{} ? 0 : int(std::lround(c.rounding * mon->m_scale * zoomScale(mon)));
            out.push_back(SClosingCover{
                .rules         = c.rules,
                .box           = box,
                .round         = round,
                .roundingPower = c.roundingPower,
                .isLayer       = c.isLayer,
                .stack         = c.stack,
            });
        }
        return out;
    }

    void startPump(bool soon) {
        if (!g_pEventLoopManager)
            return;
        if (!g_pump) {
            g_pump = makeShared<CEventLoopTimer>(PUMP_EVERY, pumpTick, nullptr);
            g_pEventLoopManager->addTimer(g_pump);
        } else if (!g_pump->armed() || (soon && g_pump->leftUs() > float(std::chrono::duration_cast<std::chrono::microseconds>(PUMP_EVERY).count())))
            g_pump->updateTimeout(PUMP_EVERY);
    }

    void syncPumpAfterFrame(const PHLMONITOR& /*mon*/, bool holding) {
        g_zeroStreak = 0;
        if (g_animBoxes.empty() && g_closing.empty() && !holding) {
            if (g_pump)
                g_pump->updateTimeout(std::nullopt);
            return;
        }
        // Always evaluate minUs across ALL covers on ALL captured monitors (deduped by
        // session and cover id) and prune dead/failed (< 0) covers BEFORE deciding whether
        // to arm g_pump, so failed covers never re-arm g_pump and ready/opening covers
        // never stall for a blind 16 ms.
        struct SCapEntry {
            MONITORID mon;
            uintptr_t owner;
            bool      live;
        };
        std::vector<SCapEntry>                    capCache;
        const auto                                isCapturedBy = [&](const PHLMONITOR& m, uintptr_t owner) {
            if (!m)
                return false;
            for (const auto& e : capCache)
                if (e.mon == m->m_id && e.owner == owner)
                    return e.live;
            const bool live = capturedBy(m, owner);
            capCache.push_back({m->m_id, owner, live});
            return live;
        };
        int64_t                                   minUs = -1;
        std::vector<std::pair<uint64_t, int64_t>> seen;
        for (auto it = g_animBoxes.begin(); it != g_animBoxes.end();) {
            const auto m = it->mon.lock();
            if (!isCapturedBy(m, it->owner)) {
                it = g_animBoxes.erase(it);
                continue;
            }
            int64_t us    = -1;
            bool    found = false;
            for (const auto& [cid, cached] : seen) {
                if (cid == it->cover) {
                    us    = cached;
                    found = true;
                    break;
                }
            }
            if (!found) {
                us = nsc_next_frame_us(it->cover);
                seen.emplace_back(it->cover, us);
            }
            if (us < 0) {
                it = g_animBoxes.erase(it);
                continue;
            }
            minUs = minUs < 0 ? us : std::min(minUs, us);
            ++it;
        }
        if (minUs < 0 && g_closing.empty() && !holding) {
            if (g_pump)
                g_pump->updateTimeout(std::nullopt);
            return;
        }
        const auto schedulePump = [](std::chrono::microseconds delay) {
            if (!g_pEventLoopManager)
                return;
            if (!g_pump) {
                g_pump = makeShared<CEventLoopTimer>(delay, pumpTick, nullptr);
                g_pEventLoopManager->addTimer(g_pump);
            } else {
                g_pump->updateTimeout(delay);
            }
        };
        if (minUs == 0) {
            // Next frame is already ready right after this capture rendered (g_zeroStreak == 0):
            // wake on the next event-loop turn instead of stalling up to 16 ms.
            schedulePump(PUMP_READY_NOW);
            return;
        }
        if (!g_closing.empty() || holding) {
            const auto    capUs   = std::chrono::duration_cast<std::chrono::microseconds>(PUMP_EVERY).count();
            const int64_t delayUs = minUs > 0 ? std::min(minUs, capUs) : capUs;
            schedulePump(std::chrono::microseconds(delayUs));
            return;
        }
        schedulePump(std::chrono::microseconds(std::min(minUs, PUMP_LONGEST_US)));
    }

    void updateClosingCoverId(const SRuleValues& rules, uint64_t coverId) {
        if (!coverId || coverKind(rules).kind != SCoverKind::MEDIA)
            return;
        auto key = rulesKey(rules);
        if (const auto it = g_closingCoverIds.find(key); it != g_closingCoverIds.end()) {
            it->second = coverId;
            return;
        }
        if (g_closingCoverIds.size() >= MAX_CLOSING)
            g_closingCoverIds.clear();
        g_closingCoverIds.emplace(std::move(key), coverId);
    }

    void armIdleGc(bool resetGrace) {
        if (!g_pEventLoopManager)
            return;
        if (resetGrace)
            g_idleForced = false;
        if (!g_idleGc) {
            g_idleGc = makeShared<CEventLoopTimer>(IDLE_GC_GRACE, idleGcTick, nullptr);
            g_pEventLoopManager->addTimer(g_idleGc);
        } else if (resetGrace || !g_idleGc->armed())
            g_idleGc->updateTimeout(IDLE_GC_GRACE);
    }

    void onScreenshareState(bool started) {
        if (!started && !anyBeingCaptured())
            armIdleGc(false);
    }

    void releaseClosing() {
        stopPump();
        stopIdleGc();
        g_animBoxes.clear();
        g_lastCovers.clear();
        g_closing.clear();
        g_closingCoverIds.clear();
        g_hidden.clear();
        g_held.clear();
        g_heldRules.clear();
        g_zeroStreak = 0;
    }

} // namespace nsc
