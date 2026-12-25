// The screencast frame: the renderMonitor hook, who captures and what they may see
// (show_to / hide_from), and where cursor zoom puts things.

#include "shim.hpp"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <drm_fourcc.h>
#include <filesystem>
#include <ranges>
#include <stdexcept>
#include <type_traits>
#include <unistd.h>

#include "desktop/state/LayerState.hpp"
#include "desktop/state/WindowState.hpp"
#include "managers/SessionLockManager.hpp"
#include "managers/eventLoop/EventLoopManager.hpp"
#include "managers/eventLoop/EventLoopTimer.hpp"
#include "output/MonitorZoomController.hpp"
#include "plugins/PluginAPI.hpp"
#include "protocols/types/Buffer.hpp"
#include "render/Renderer.hpp"

#include <hyprutils/utils/ScopeGuard.hpp>

// The screencast frame's m_session is private, and upstream offers no public event
// for drawing into the screencast frame. Everything this header pulls in is already
// included above, so `private public` only affects its own classes.
#define private public
#include "managers/screenshare/ScreenshareManager.hpp"
#undef private

// Compile-time guards against silent upstream signature drift on hooked private/internal methods.
static_assert(std::is_same_v<decltype(&Screenshare::CScreenshareFrame::renderMonitor), void (Screenshare::CScreenshareFrame::*)(Render::CRenderContext&)>);
static_assert(std::is_same_v<decltype(&Monitor::CMonitorZoomController::applyZoomTransform), void (Monitor::CMonitorZoomController::*)(Render::CRenderContext&, CBox&)>);

namespace nsc {

    namespace {

        // renderMonitor may be hooked by another plugin (gloview takes it while
        // noshare-cover isn't loaded). In that case don't fail the load, keep retrying
        // the hook: gloview releases the function once it sees noshare-cover after a
        // config reload. The timer is ours and is removed in PLUGIN_EXIT.
        void*               g_hookTarget = nullptr;
        SP<CEventLoopTimer> g_hookRetry;
        constexpr auto      HOOK_RETRY_EVERY = std::chrono::milliseconds(500);
        CFunctionHook*      g_hook           = nullptr;
        bool                g_inRenderMonitor = false;

        // Cursor zoom (cursor:zoom_factor). The screencast copies the monitor image after
        // the zoom, but Hyprland's no_screen_share boxes (and, before this, our covers) use
        // unzoomed coordinates, so under zoom they miss the windows. Hyprland computes the
        // zoom in CMonitorZoomController::applyZoomTransform right before it saves the image
        // for the screencast; we record the result per monitor and map every box through it.
        struct SZoom {
            CBox     box;  // the zoomed monitor image, in monitor pixels
            Vector2D full; // unzoomed monitor size, in pixels
        };

        std::unordered_map<MONITORID, SZoom> g_zoom;
        CFunctionHook*                       g_zoomHook = nullptr;

        void recordZoom(const PHLMONITOR& mon, const CBox& monbox) {
            const auto full  = mon->m_transformedSize;
            const bool valid = std::isfinite(monbox.x) && std::isfinite(monbox.y) && std::isfinite(monbox.w) && std::isfinite(monbox.h) && std::isfinite(full.x) &&
                std::isfinite(full.y) && monbox.w > 0.0 && monbox.h > 0.0 && full.x > 0.0 && full.y > 0.0;
            if (!valid || (std::abs(monbox.x) < 0.5 && std::abs(monbox.y) < 0.5 && std::abs(monbox.w - full.x) < 0.5 && std::abs(monbox.h - full.y) < 0.5))
                g_zoom.erase(mon->m_id);
            else {
                const auto it = g_zoom.find(mon->m_id);
                if (it == g_zoom.end() || it->second.box != monbox)
                    NSC_TRACE("zoom %s: %.0f,%.0f %.0fx%.0f of %.0fx%.0f\n", mon->m_name.c_str(), monbox.x, monbox.y, monbox.w, monbox.h, full.x, full.y);
                g_zoom[mon->m_id] = SZoom{.box = monbox, .full = full};
            }
        }

        // Only the normal monitor render feeds the screencast.
        using ApplyZoomFn = void (*)(Monitor::CMonitorZoomController*, Render::CRenderContext&, CBox&);

        void hkApplyZoom(Monitor::CMonitorZoomController* self, Render::CRenderContext& ctx, CBox& monbox) {
            reinterpret_cast<ApplyZoomFn>(g_zoomHook->m_original)(self, ctx, monbox);
            try {
                if (const auto mon = ctx.m_data.pMonitor.lock(); mon && ctx.m_mode == Render::RENDER_MODE_NORMAL)
                    recordZoom(mon, monbox);
            } catch (...) {
                NSC_TRACE("hook: applyZoomTransform exception\n");
            }
        }

        // Cached capture client identity keyed by (wl_client*, pid): wl_client_get_credentials
        // is an in-memory libwayland read (0 syscalls), avoiding 60-240 readlink("/proc/pid/exe")
        // syscalls per second during a stream when show_to / hide_from is set.
        struct SCachedClient {
            wl_client*                            client = nullptr;
            pid_t                                 pid    = 0;
            SClientId                             id;
            std::chrono::steady_clock::time_point seen;
        };

        std::vector<SCachedClient> g_clientCache;
        constexpr size_t           MAX_CLIENT_CACHE = 32;
        constexpr auto             CLIENT_CACHE_TTL = std::chrono::seconds(5);

        // Capture client behind this frame: the portal for PipeWire streams (browsers,
        // Discord), or wf-recorder, grim, obs (wlrobs)... when they capture directly.
        // Empty name if it can't be found out.
        SClientId captureClient(Screenshare::CScreenshareFrame* frame) {
            // the session is owned by a unique pointer in the manager: its weak pointer can't be
            // lock()ed (hyprutils asserts), only checked and read
            if (!frame || frame->m_session.expired())
                return {};
            const auto* session = frame->m_session.get();
            if (!session || session->m_stopped || !session->m_client)
                return {};
            pid_t pid = 0;
            uid_t uid = 0;
            gid_t gid = 0;
            wl_client_get_credentials(session->m_client, &pid, &uid, &gid);
            if (pid <= 0)
                return {};

            const auto now = std::chrono::steady_clock::now();
            for (auto& e : g_clientCache) {
                if (e.client == session->m_client && e.pid == pid) {
                    e.seen = now;
                    return e.id;
                }
            }

            SClientId id;
            char      buf[4096];
            char      procPath[64];
            std::snprintf(procPath, sizeof(procPath), "/proc/%d/exe", int(pid));
            const auto n = readlink(procPath, buf, sizeof(buf) - 1);
            if (n <= 0) {
                // exe needs ptrace read access, which some setups deny; comm is always
                // readable (first 15 chars of the executable name)
                NSC_TRACE("capture client pid %d: /proc/pid/exe: %s, falling back to comm\n", (int)pid, std::strerror(errno));
                id.fromComm = true;
                std::snprintf(procPath, sizeof(procPath), "/proc/%d/comm", int(pid));
                if (FILE* f = std::fopen(procPath, "r")) {
                    if (std::fgets(buf, sizeof(buf), f))
                        id.name = buf;
                    std::fclose(f);
                }
                while (!id.name.empty() && (id.name.back() == '\n' || id.name.back() == '\r'))
                    id.name.pop_back();
            } else {
                id.path = std::string(buf, n);
                if (id.path.ends_with(" (deleted)")) // the binary was updated while running
                    id.path.resize(id.path.size() - 10);
                const auto slash = id.path.rfind('/');
                id.name          = slash == std::string::npos ? id.path : id.path.substr(slash + 1);
            }

            std::erase_if(g_clientCache, [&](const SCachedClient& e) { return now - e.seen >= CLIENT_CACHE_TTL; });
            if (g_clientCache.size() >= MAX_CLIENT_CACHE)
                g_clientCache.clear();
            g_clientCache.push_back({session->m_client, pid, id, now});
            return id;
        }

        // A full-path entry with ~ expanded and symlinks resolved, the way /proc/<pid>/exe
        // shows it (/run/current-system/sw/bin/grim -> /nix/store/<hash>-grim/bin/grim).
        // Resolved again after a second, not on every frame: a NixOS switch or a package
        // update moves the target while the config stays the same.
        struct SResolvedPath {
            std::string                           key;
            std::string                           path;
            std::chrono::steady_clock::time_point at;
        };

        // Emptied on every config reload (forgetCaptureClients); between reloads the lists can
        // still change (hyprctl eval), hence the limit. Small vector avoids std::string
        // allocation on lookup.
        std::vector<SResolvedPath> g_resolvedPaths;
        constexpr size_t           MAX_RESOLVED_PATHS = 64;

        const std::string& resolvedPath(std::string_view entry) {
            const auto now = std::chrono::steady_clock::now();
            SResolvedPath* found = nullptr;
            for (auto& e : g_resolvedPaths) {
                if (e.key == entry) {
                    found = &e;
                    break;
                }
            }
            if (!found) {
                if (g_resolvedPaths.size() >= MAX_RESOLVED_PATHS)
                    g_resolvedPaths.clear();
                found = &g_resolvedPaths.emplace_back(SResolvedPath{.key = std::string(entry)});
            }
            if (found->path.empty() || now - found->at >= std::chrono::seconds(1)) {
                std::string raw(entry);
                if (raw.starts_with("~/"))
                    if (const char* home = std::getenv("HOME"))
                        raw = home + raw.substr(1);
                std::error_code ec;
                const auto      canon = std::filesystem::weakly_canonical(raw, ec);
                found->path           = ec ? raw : canon.string();
                found->at             = now;
            }
            return found->path;
        }

        // "grim, /usr/bin/obs  wf-recorder" -> contains(id). An entry with a slash is a full
        // path and matches only that executable, so a copy elsewhere doesn't pass.
        bool listHas(std::string_view list, const SClientId& id) {
            if (id.name.empty())
                return false;
            size_t i = 0;
            while (i < list.size()) {
                const auto start = list.find_first_not_of(", \t", i);
                if (start == std::string_view::npos)
                    break;
                const auto end   = list.find_first_of(", \t", start);
                const auto entry = list.substr(start, end == std::string_view::npos ? std::string_view::npos : end - start);
                if (id.fromComm) {
                    // show_to never lets a comm name through (see sees), so for hide_from a
                    // match only hides more: compare with the entry's file name, cut to 15
                    // chars like comm (xdg-desktop-portal-hyprland -> xdg-desktop-por)
                    const auto slash = entry.rfind('/');
                    const auto file  = slash == std::string_view::npos ? entry : entry.substr(slash + 1);
                    if (file == id.name || (id.name.size() == 15 && file.size() > 15 && file.starts_with(id.name)))
                        return true;
                } else if (entry.contains('/') ? resolvedPath(entry) == id.path : entry == id.name)
                    return true;
                i = end;
            }
            return false;
        }

        bool hasEntries(std::string_view list) {
            return list.find_first_not_of(", \t") != std::string_view::npos;
        }

        // comm names already told about (see sees); told again after a config reload
        std::unordered_set<std::string> g_commWarned;

        // A function's own symbol, by its qualified name: not one whose name only starts the
        // same (CScreenshareFrame::renderMonitorRegion), nor a lambda or anything else local to
        // it ("...renderMonitor(Render::CRenderContext&)::{lambda()#1}::operator()() const").
        // The parameter list itself is left out: nm and llvm-nm may spell it differently.
        bool isFunction(std::string_view demangled, std::string_view name) {
            const auto at = demangled.find(std::string(name) + "(");
            return at != std::string_view::npos && demangled.find(")::", at) == std::string_view::npos;
        }

        // The surfaces this client may see get no_screen_share switched off for the cover
        // pass as well, so paintCovers treats them as normal windows: no cover, occlusion
        // and redraws as for any other window.
        void revealFor(const SCaptureClient& client, std::unordered_set<uintptr_t>& keys, std::vector<SSuppressed>& out) {
            const auto consider = [&](const auto& view, Desktop::Types::COverridableVar<bool>& var, const SRuleValues& rules) {
                if (!client.sees(rules))
                    return;
                std::optional<bool> prev;
                if (var.hasValue() && var.getPriority() == Desktop::Types::PRIORITY_SET_PROP)
                    prev = var.value();
                SSuppressed entry{.prev = prev};
                if constexpr (std::is_same_v<std::decay_t<decltype(view)>, PHLWINDOW>)
                    entry.win = view;
                else
                    entry.layer = view;
                // Push before mutating so an allocation failure leaves no unrestored override.
                out.push_back(std::move(entry));
                var.set(false, Desktop::Types::PRIORITY_SET_PROP);
                keys.insert(reinterpret_cast<uintptr_t>(view.get()));
            };
            if (const auto& ws = Desktop::windowState()) {
                for (const auto& w : ws->windows())
                    if (w && w->m_ruleApplicator && w->m_ruleApplicator->noScreenShare().valueOrDefault())
                        consider(w, w->m_ruleApplicator->noScreenShare(), ruleValuesFor(w));
            }
            if (const auto& ls = Desktop::layerState()) {
                for (const auto& l : ls->layers())
                    if (l && l->m_ruleApplicator && l->m_ruleApplicator->noScreenShare().valueOrDefault())
                        consider(l, l->m_ruleApplicator->noScreenShare(), ruleValuesFor(l));
            }
            if (!out.empty())
                NSC_TRACE("capture client sees %zu hidden surface(s) as they are\n", out.size());
        }

        // A surface that stops being hidden while it's still on screen keeps its last cover for
        // the same close_hold / no_screen_share_cover_hold as a closing one: a browser changes
        // the window title before it repaints, so with a rule that matches the title the old
        // page would reach the stream for a frame or two when you switch away. The hold counts
        // from the moment it stopped being hidden (see SHidden), with the rules it had then.
        // Surfaces this client may see with those rules (show_to / hide_from) are not held for
        // it; they join revealed, as they are still covered for the other clients.
        void holdUnhidden(std::unordered_set<uintptr_t>& revealed, const SCaptureClient& client, std::vector<SSuppressed>& out) {
            const auto now  = std::chrono::steady_clock::now();
            const auto keep = [&](const auto& view, Desktop::Types::COverridableVar<bool>& var) {
                const auto key = reinterpret_cast<uintptr_t>(view.get());
                if (revealed.contains(key))
                    return; // hidden, and this client sees it as it is
                const bool hidden = var.valueOrDefault();
                if (!hidden && g_hidden.empty())
                    return;
                const auto h = trackHidden(view, hidden, now);
                if (hidden || !h || !h->since || now - *h->since >= holdFor(h->rules))
                    return;
                if (client.sees(h->rules)) {
                    revealed.insert(key);
                    return;
                }
                std::optional<bool> prev;
                if (var.hasValue() && var.getPriority() == Desktop::Types::PRIORITY_SET_PROP)
                    prev = var.value();
                SSuppressed entry{.prev = prev};
                if constexpr (std::is_same_v<std::decay_t<decltype(view)>, PHLWINDOW>)
                    entry.win = view;
                else
                    entry.layer = view;
                out.push_back(std::move(entry));
                var.set(true, Desktop::Types::PRIORITY_SET_PROP);
                g_held.insert(key);
                g_heldRules[key] = h->rules;
            };
            if (const auto& ws = Desktop::windowState()) {
                for (const auto& w : ws->windows())
                    if (w && w->m_ruleApplicator && w->mapped())
                        keep(w, w->m_ruleApplicator->noScreenShare());
            }
            if (const auto& ls = Desktop::layerState()) {
                for (const auto& l : ls->layers())
                    if (l && l->m_ruleApplicator && viewVisible(l))
                        keep(l, l->m_ruleApplicator->noScreenShare());
            }
            if (!out.empty())
                NSC_TRACE("holding the cover of %zu surface(s) that just stopped being hidden\n", out.size());
        }

        // original: Hyprland's renderMonitor for this frame
        // revealedKeys: hidden surfaces this client sees as they are (see revealFor), and those
        // held for the other clients only (see holdUnhidden)
        template <class F>
        void renderMonitorWithCovers(Screenshare::CScreenshareFrame* self, Render::CRenderContext& ctx, const F& original, const SCaptureClient& client,
                                     const std::unordered_set<uintptr_t>& revealedKeys) {
            g_painted = CRegion{};
            bool                      left   = false;
            bool                      cursor = self && self->m_overlayCursor; // the scene has the software cursor
            SP<Render::ITexture>      image; // what Hyprland draws the frame from, for blur and pixelate
            std::optional<CSceneSwap> scene;
            bool                      redrawn = false; // other plugins spoke about a picture of ours
            const auto                endRedraw = [&redrawn] {
                if (std::exchange(redrawn, false))
                    nsc_redraw_ends();
            };
            const Hyprutils::Utils::CScopeGuard backToMonitor{endRedraw};
            {
                const auto mon = ctx.m_data.pMonitor.lock();
                if (mon && self && self->m_session) {
                    const bool isRegion = self->m_session->m_type == Screenshare::SHARE_REGION;
                    const auto gone     = transparentOn(mon, self->m_session->m_captureBox.pos(), self->bufferSize(), isRegion, client);
                    if (!gone.keys.empty() || gone.closing) {
                        // Hyprland's picture of the monitor has a software cursor whatever the
                        // capture asked for, and the scene stands in for that picture: without the
                        // cursor a stream that didn't ask (Discord) would lose it for as long as a
                        // transparent surface is shown. A client that sees hidden surfaces as they
                        // are (a screenshot tool, a shell's own captures) gets what it asked for.
                        cursor = cursor || !client.sees(SRuleValues{});
                        // An overlay of another plugin is drawn into the scene again, or no more.
                        nsc_redraw_begins(mon->m_id);
                        redrawn = true;
                        left    = scene.emplace(ctx, mon, gone.keys, cursor).drawn();
                        if (!left) // the monitor's own picture is captured after all
                            endRedraw();
                    }
                }
                if (mon && !mon->resources().expired())
                    image = mon->resources()->getMirrorTexture(); // the scene, if it was swapped in
                // Hyprland's boxes are always switched off and drawn by us: under zoom they land
                // in the wrong place, and they are drawn over everything, including windows that
                // sit on top of a hidden one.
                const auto                          suppressed = suppressNoScreenShare();
                const Hyprutils::Utils::CScopeGuard unsuppress{[&] { restoreNoScreenShare(suppressed); }};
                original();
                if (scene)
                    scene->restoreMirror();
            }
            paintCovers(ctx, self, client, revealedKeys, left, image);
            // `scene` stays alive until here so its work buffer cannot be reused by
            // CWorkBufferPool while `image` still references its texture during paintCovers().
            if (const auto mon = ctx.m_data.pMonitor.lock(); mon && self && self->m_session)
                // the monitor's own picture has a software cursor whatever the capture asked
                // for; the scene drawn in its place has it as decided above
                cursorOverCovers(ctx, mon, self->m_session->m_captureBox.pos(), cursor || !left);
        }

        // A capture into a client's dmabuf (portal streams: Discord, OBS) renders straight into a
        // GL renderbuffer, which has no texture. Blur reads the render target, so under a
        // translucent window over a cover Hyprland fell back to its cached blur of the wallpaper.
        // With blur on, such a frame is drawn into a pooled work buffer and copied over at
        // the end, the way Hyprland draws a stored frame (m_tempFB).
        //
        // The copy is a whole frame more to draw, and the only thing that blurs what is under it
        // is a translucent blurring window redrawn over a cover (redrawWindow). So the detour is
        // taken only when a non-hidden translucent window (without noBlur) is stacked above AND
        // overlaps a hidden or closing window on the monitor.
        void subtractRoundedLocal(CRegion& region, const CBox& b, int r) {
            r = std::clamp(r, 0, int(std::min(b.w, b.h) / 2));
            region.subtract(CBox{b.x + r, b.y, b.w - 2 * r, b.h});
            region.subtract(CBox{b.x, b.y + r, b.w, b.h - 2 * r});
        }

        bool mayBlurOverCover(const PHLMONITOR& mon, const Vector2D& capturePos, const Vector2D& captureSize, const SCaptureClient& client,
                              const std::unordered_set<uintptr_t>& revealed) {
            struct SWinEntry {
                CBox   box;
                CBox   area;
                int    corner = 0;
                int    layer  = 0;
                size_t order  = 0;
                bool   opaque = false;
                bool   hidden = false;
                bool   gone   = false;
                bool   blur   = false;
            };
            if (nsc_overlaid(mon->m_id))
                return tilesMayBlur(mon, capturePos, revealed); // no window gets a cover where it is, see paintCovers
            const auto res = mon->resources();
            const bool canSwapScene =
                !res.expired() && res->hasMirrorFB() && !mon->isMirror() && !(g_pSessionLockManager && g_pSessionLockManager->isSessionLocked());
            const auto             now = std::chrono::steady_clock::now();
            std::vector<SWinEntry> all;
            bool                   anyHidden = false, anyBlur = false;
            size_t                 order = 0;
            if (const auto& ws = Desktop::windowState()) {
                for (const auto& w : ws->windows()) {
                    if (!w || !w->m_ruleApplicator)
                        continue;
                    const auto geo = windowGeo(w, mon, capturePos);
                    if (!geo)
                        continue;
                    const size_t idx = order++;
                    SWinEntry    e{
                           .box    = geo->box,
                           .area   = geo->area,
                           .corner = geo->corner,
                           .layer  = geo->layer,
                           .order  = idx,
                           .opaque = geo->opaque,
                    };
                    if (w->m_ruleApplicator->noScreenShare().valueOrDefault()) {
                        e.gone   = canSwapScene && transparentCover(ruleValuesFor(w));
                        e.hidden = !e.gone;
                        anyHidden |= e.hidden;
                    } else if (!geo->opaque && !geo->bent && !w->m_ruleApplicator->noBlur().valueOrDefault()) {
                        // Match redrawWindow(): client-side alpha surfaces (e.g. transparent
                        // terminals) have windowAlpha(w) == 1.0 but !geo->opaque, whereas bent
                        // (wobbling) windows draw into a standalone canvas without blur.
                        e.blur  = true;
                        anyBlur = true;
                    }
                    all.push_back(e);
                }
            }
            for (const auto& c : g_closing) {
                if (c.isLayer || c.mon.lock() != mon || (c.holdUntil && now >= *c.holdUntil))
                    continue;
                if (client.sees(c.rules) || (canSwapScene && transparentCover(c.rules)))
                    continue;
                const auto box =
                    zoomed(mon, CBox{c.box.x, c.box.y, std::max(c.box.w, 5.0), std::max(c.box.h, 5.0)}.translate(-mon->m_position).scale(mon->m_scale)).translate(-capturePos);
                if (box.w >= 1 && box.h >= 1) {
                    // Closing covers append after live windows (matching paintCovers visible[]).
                    all.push_back({.box = box, .area = box, .layer = c.stack, .order = order++, .hidden = true});
                    anyHidden = true;
                }
            }
            if (!anyHidden || !anyBlur)
                return false;

            const auto isAbove = [](const SWinEntry& a, const SWinEntry& b) {
                return a.layer > b.layer || (a.layer == b.layer && a.order > b.order);
            };

            for (size_t hi = 0; hi < all.size(); ++hi) {
                const auto& h = all[hi];
                if (!h.hidden)
                    continue;
                CRegion hVis{h.area};
                if (captureSize.x >= 1 && captureSize.y >= 1)
                    hVis.intersect(0.0, 0.0, captureSize.x, captureSize.y);
                if (hVis.empty())
                    continue;
                for (size_t oi = 0; oi < all.size(); ++oi) {
                    if (oi == hi || !all[oi].opaque || all[oi].gone)
                        continue;
                    if (isAbove(all[oi], h))
                        subtractRoundedLocal(hVis, all[oi].box, all[oi].corner);
                }
                if (hVis.empty())
                    continue;
                for (size_t ti = 0; ti < all.size(); ++ti) {
                    const auto& t = all[ti];
                    if (!t.blur || !isAbove(t, h) || !t.area.overlaps(h.area))
                        continue;
                    CRegion inter{hVis};
                    inter.intersect(CRegion{t.area});
                    if (inter.empty())
                        continue;
                    for (size_t oi = 0; oi < all.size(); ++oi) {
                        if (oi == ti || !all[oi].opaque || all[oi].gone)
                            continue;
                        if (isAbove(all[oi], t))
                            subtractRoundedLocal(inter, all[oi].box, all[oi].corner);
                    }
                    if (!inter.empty())
                        return true;
                }
            }
            return false;
        }

        SP<Render::IFramebuffer> offscreenFor(const SP<Render::IFramebuffer>& target, const PHLMONITOR& mon, const Vector2D& capturePos, const SCaptureClient& client,
                                              const std::unordered_set<uintptr_t>& revealed) {
            if (!blurEnabled() || blurSize() <= 0 || !target || target->getTexture() || target->m_size.x < 1 || target->m_size.y < 1 || !mon || mon->resources().expired() ||
                !mayBlurOverCover(mon, capturePos, target->m_size, client, revealed))
                return nullptr;
            const auto format = target->m_drmFormat != DRM_FORMAT_INVALID ? target->m_drmFormat : DRM_FORMAT_ARGB8888;
            const auto res    = mon->resources();
            auto       desc   = target->imageDescription();
            if (desc.expired())
                desc = mon->m_imageDescription;
            if (desc.expired() && g_pHyprRenderer)
                desc = g_pHyprRenderer->workBufferImageDescription(g_pHyprRenderer->context());
            if (desc.expired())
                return nullptr;
            const bool full = target->m_size == mon->m_transformedSize;
            auto       fb   = full ? res->getUnusedWorkBuffer(format, desc) : res->getUnusedWorkBuffer(format, desc, target->m_size);
            if (!fb || fb->m_size != target->m_size)
                return nullptr; // not drawable in this format: render as before
            return fb;
        }

        // Fast O(W+L) skip check when nothing is hidden, held, closing, tracked, or covered
        // by another plugin: bypasses rule cache, geometry scans, and paintCovers completely.
        bool hasAnyCoverWork() {
            if (!g_hidden.empty() || !g_closing.empty() || !g_lastCovers.empty() || !g_animBoxes.empty() || nsc_has_extra_rects())
                return true;
            if (const auto& ws = Desktop::windowState()) {
                for (const auto& w : ws->windows())
                    if (w && w->m_ruleApplicator && w->m_ruleApplicator->noScreenShare().valueOrDefault())
                        return true;
            }
            if (const auto& ls = Desktop::layerState()) {
                for (const auto& l : ls->layers())
                    if (l && l->m_ruleApplicator && l->m_ruleApplicator->noScreenShare().valueOrDefault())
                        return true;
            }
            return false;
        }

        void hkRenderMonitor(Screenshare::CScreenshareFrame* self, Render::CRenderContext& ctx) {
            using Fn            = void (*)(Screenshare::CScreenshareFrame*, Render::CRenderContext&);
            bool       ranOrig  = false;
            const auto original = [&] {
                ranOrig = true;
                reinterpret_cast<Fn>(g_hook->m_original)(self, ctx);
            };
            if (!self || self->m_session.expired() || self->done()) {
                original();
                return;
            }
            const auto shareType = self->m_session->m_type;
            if ((shareType != Screenshare::SHARE_MONITOR && shareType != Screenshare::SHARE_REGION) || g_inRenderMonitor || !hasAnyCoverWork()) {
                original();
                return;
            }
            g_inRenderMonitor = true;
            const Hyprutils::Utils::CScopeGuard leaveHook{[&] { g_inRenderMonitor = false; }};
            try {
                NSC_TRACE("hook: renderMonitor\n");
                const CRuleCache              rules; // every lookup below is for this one frame
                std::unordered_set<uintptr_t> revealedKeys;
                const SCaptureClient          client{.frame = self, .globalShow = cfgString(g_cfgShowTo), .globalHide = cfgString(g_cfgHideFrom)};
                std::vector<SSuppressed>      revealed;
                std::vector<SSuppressed>      held;
                const Hyprutils::Utils::CScopeGuard restore{[&] {
                    restoreNoScreenShare(held);
                    restoreNoScreenShare(revealed);
                    g_held.clear();
                    g_heldRules.clear();
                }};
                revealFor(client, revealedKeys, revealed);
                holdUnhidden(revealedKeys, client, held);

                // what is hidden and what is translucent is settled above (revealed, held)
                const auto target = ctx.m_data.currentFB;
                const auto off    = self->m_session ? offscreenFor(target, ctx.m_data.pMonitor.lock(), self->m_session->m_captureBox.pos(), client, revealedKeys) : nullptr;
                if (!off) {
                    renderMonitorWithCovers(self, ctx, original, client, revealedKeys);
                    return;
                }
                NSC_TRACE("frame drawn off screen: a translucent window may blur a cover\n");
                const CBox    full{{}, target->m_size};
                const CRegion region{full};
                {
                    const auto bound = g_pHyprRenderer->bindTempFB(ctx, off);
                    g_pHyprRenderer->draw(ctx, CClearPassElement::SClearData{{0.F, 0.F, 0.F, 0.F}}, region);
                    renderMonitorWithCovers(self, ctx, original, client, revealedKeys);
                }
                g_pHyprRenderer->draw(ctx, CTexPassElement::SRenderData{.tex = off->getTexture(), .box = full}, region);
            } catch (...) {
                NSC_TRACE("hook: renderMonitor exception caught\n");
                if (!ranOrig)
                    original();
            }
        }

        bool tryInstallHook() {
            if (g_hook)
                return true;
            auto* h = HyprlandAPI::createFunctionHook(g_handle, g_hookTarget, reinterpret_cast<void*>(&hkRenderMonitor));
            if (h && h->hook()) {
                g_hook = h;
                return true;
            }
            if (h)
                HyprlandAPI::removeFunctionHook(g_handle, h);
            return false;
        }

        void stopHookRetry() {
            if (!g_hookRetry)
                return;
            g_hookRetry->cancel();
            if (g_pEventLoopManager)
                g_pEventLoopManager->removeTimer(g_hookRetry);
            g_hookRetry.reset();
        }

        // Whether a session that passes pred captures mon right now (see beingCaptured).
        template <class P>
        bool captured(const PHLMONITOR& mon, const P& pred) {
            const auto& mgr = Screenshare::mgr();
            if (!mon || !mgr)
                return false;
            const auto ofMonitor = [&](const Screenshare::CScreenshareSession* s) {
                return s && !s->m_stopped && (s->m_type == Screenshare::SHARE_MONITOR || s->m_type == Screenshare::SHARE_REGION) && s->m_monitor == mon && pred(s);
            };
            // sessions and frames are owned by unique pointers: their weak pointers are only
            // checked and read, never locked (hyprutils asserts)
            return std::ranges::any_of(mgr->m_sessions, [&](const auto& s) { return !s.expired() && s->m_sharing && ofMonitor(s.get()); }) ||
                std::ranges::any_of(mgr->m_pendingFrames, [&](const auto& f) { return !f.expired() && !f->done() && !f->m_session.expired() && ofMonitor(f->m_session.get()); });
        }

    } // namespace

    // Unzoomed monitor pixel box -> where it ends up in the screencast image.
    CBox zoomed(const PHLMONITOR& mon, const CBox& b) {
        if (!mon)
            return b;
        const auto it = g_zoom.find(mon->m_id);
        if (it == g_zoom.end() || it->second.full.x <= 0.0 || it->second.full.y <= 0.0 || it->second.box.w <= 0.0 || it->second.box.h <= 0.0)
            return b;
        const auto&  z  = it->second;
        const double sx = z.box.w / z.full.x;
        const double sy = z.box.h / z.full.y;
        if (!std::isfinite(sx) || !std::isfinite(sy))
            return b;
        return CBox{z.box.x + b.x * sx, z.box.y + b.y * sy, b.w * sx, b.h * sy};
    }

    double zoomScale(const PHLMONITOR& mon) {
        if (!mon)
            return 1.0;
        const auto it = g_zoom.find(mon->m_id);
        if (it == g_zoom.end() || it->second.full.x <= 0.0 || it->second.box.w <= 0.0)
            return 1.0;
        const double s = it->second.box.w / it->second.full.x;
        return (std::isfinite(s) && s > 0.0) ? s : 1.0;
    }

    // keep: surfaces (by address) that stay hidden
    std::vector<SSuppressed> suppressNoScreenShare(const std::unordered_set<uintptr_t>& keep) {
        std::vector<SSuppressed> out;
        const auto               off = [&](const auto& view, Desktop::Types::COverridableVar<bool>& var) {
            if (!var.valueOrDefault())
                return;
            std::optional<bool> prev;
            if (var.hasValue() && var.getPriority() == Desktop::Types::PRIORITY_SET_PROP)
                prev = var.value();
            var.set(false, Desktop::Types::PRIORITY_SET_PROP);
            SSuppressed entry{.prev = prev};
            if constexpr (std::is_same_v<std::decay_t<decltype(view)>, PHLWINDOW>)
                entry.win = view;
            else
                entry.layer = view;
            out.push_back(std::move(entry));
        };
        if (const auto& ws = Desktop::windowState()) {
            for (const auto& w : ws->windows())
                if (w && w->m_ruleApplicator && !keep.contains(reinterpret_cast<uintptr_t>(w.get())))
                    off(w, w->m_ruleApplicator->noScreenShare());
        }
        if (const auto& ls = Desktop::layerState()) {
            for (const auto& l : ls->layers())
                if (l && l->m_ruleApplicator && !keep.contains(reinterpret_cast<uintptr_t>(l.get())))
                    off(l, l->m_ruleApplicator->noScreenShare());
        }
        return out;
    }

    void restoreNoScreenShare(const std::vector<SSuppressed>& suppressed) {
        const auto apply = [](Desktop::Types::COverridableVar<bool>& var, const std::optional<bool>& prev) {
            if (prev)
                var.set(*prev, Desktop::Types::PRIORITY_SET_PROP);
            else
                var.unset(Desktop::Types::PRIORITY_SET_PROP);
        };
        for (const auto& e : suppressed) {
            if (const auto w = e.win.lock(); w && w->m_ruleApplicator)
                apply(w->m_ruleApplicator->noScreenShare(), e.prev);
            else if (const auto l = e.layer.lock(); l && l->m_ruleApplicator)
                apply(l->m_ruleApplicator->noScreenShare(), e.prev);
        }
    }

    // Whether a client captures mon right now: a frame went out in the last half second
    // (m_sharing), or one waits for the next commit. Hyprland's isOutputBeingSSd only asks
    // whether a session exists, and a wlr-screencopy session (xdg-desktop-portal-hyprland,
    // wf-recorder) is kept until the monitor goes away, even after its client has gone: after
    // the first portal stream it stayed true until logout, and animated covers on screen got
    // the monitor repainted 60 times a second with nothing capturing it.
    bool anyBeingCaptured() {
        const auto& mgr = Screenshare::mgr();
        if (!mgr)
            return false;
        const auto active = [](const Screenshare::CScreenshareSession* s) {
            return s && !s->m_stopped && (s->m_type == Screenshare::SHARE_MONITOR || s->m_type == Screenshare::SHARE_REGION);
        };
        return std::ranges::any_of(mgr->m_sessions, [&](const auto& s) { return !s.expired() && s->m_sharing && active(s.get()); }) ||
            std::ranges::any_of(mgr->m_pendingFrames, [&](const auto& f) { return !f.expired() && !f->done() && !f->m_session.expired() && active(f->m_session.get()); });
    }

    bool beingCaptured(const PHLMONITOR& mon) {
        return captured(mon, [](const Screenshare::CScreenshareSession*) { return true; });
    }

    // The same for one session. Only its address is compared: a session that is gone isn't
    // found among the live ones, and is never touched.
    bool capturedBy(const PHLMONITOR& mon, uintptr_t session) {
        return session && captured(mon, [&](const Screenshare::CScreenshareSession* s) { return reinterpret_cast<uintptr_t>(s) == session; });
    }

    // Hidden windows are hidden from every capture by default. show_to lets chosen
    // clients see them (own screenshots); hide_from, if set, hides only from its list
    // (a client that can't be identified is still covered). A window or layer rule with
    // its own no_screen_share_show_to / no_screen_share_hide_from uses only those.
    //
    // A name from comm is set by the process itself, so it never passes show_to (that
    // client counts as unknown); for hide_from it's enough to hide from it.
    bool SCaptureClient::sees(const SRuleValues& rules) const {
        const bool             ruleLists = rules.showTo || rules.hideFrom;
        const std::string_view show      = ruleLists ? (rules.showTo ? std::string_view{*rules.showTo} : std::string_view{}) : std::string_view{globalShow};
        const std::string_view hide      = ruleLists ? (rules.hideFrom ? std::string_view{*rules.hideFrom} : std::string_view{}) : std::string_view{globalHide};
        if (!hasEntries(show) && !hasEntries(hide))
            return false;
        if (!id) {
            id = captureClient(frame);
            NSC_TRACE("capture client: %s%s\n", id->name.empty() ? "(unknown)" : id->name.c_str(), id->fromComm ? " (comm)" : "");
        }
        if (hasEntries(hide))
            return !id->name.empty() && !listHas(hide, *id);
        if (id->fromComm) {
            // it would have been let through by its name: say once why it isn't
            if (listHas(show, *id) && g_commWarned.insert(id->name).second)
                notify("noshare-cover: capture client \"" + id->name +
                           "\" is known only by its process name (its /proc/<pid>/exe can't be read), show_to doesn't apply to it",
                       10000);
            return false;
        }
        return listHas(show, *id);
    }

    void installHooks() {
        void* target = nullptr;
        for (const auto& match : HyprlandAPI::findFunctionsByName(g_handle, "renderMonitor")) {
            if (isFunction(match.demangled, "CScreenshareFrame::renderMonitor")) {
                target = match.address;
                break;
            }
        }
        if (!target)
            throw std::runtime_error("noshare-cover: CScreenshareFrame::renderMonitor not found");

        // Optional: without it covers just don't follow cursor zoom.
        for (const auto& match : HyprlandAPI::findFunctionsByName(g_handle, "applyZoomTransform")) {
            if (!isFunction(match.demangled, "CMonitorZoomController::applyZoomTransform"))
                continue;
            g_zoomHook = HyprlandAPI::createFunctionHook(g_handle, match.address, reinterpret_cast<void*>(&hkApplyZoom));
            if (g_zoomHook && !g_zoomHook->hook()) {
                HyprlandAPI::removeFunctionHook(g_handle, g_zoomHook);
                g_zoomHook = nullptr;
            }
            break;
        }
        NSC_TRACE("zoom hook: %s\n", g_zoomHook ? "on" : "off");

        g_hookTarget = target;
        if (!tryInstallHook() && g_pEventLoopManager) {
            // Hooked by another plugin. Wait until it's released (newer gloview does this
            // right after a config reload); until then no covers are drawn.
            NSC_TRACE("renderMonitor busy, retrying\n");
            g_hookRetry = makeShared<CEventLoopTimer>(
                HOOK_RETRY_EVERY,
                [](SP<CEventLoopTimer> self, void*) {
                    try {
                        if (tryInstallHook()) {
                            NSC_TRACE("renderMonitor hooked after retry\n");
                            self->updateTimeout(std::nullopt);
                            return;
                        }
                        self->updateTimeout(HOOK_RETRY_EVERY);
                    } catch (...) {
                        NSC_TRACE("renderMonitor retry timer exception\n");
                        self->updateTimeout(std::nullopt);
                    }
                },
                nullptr);
            g_pEventLoopManager->addTimer(g_hookRetry);
        }
    }

    // Before anything else on unload: Hyprland cleans up hooks only after PLUGIN_EXIT, and
    // a screencast frame in between must not land in the unloaded core.
    void removeHooks() {
        stopHookRetry();
        if (g_hook) {
            HyprlandAPI::removeFunctionHook(g_handle, g_hook);
            g_hook = nullptr;
        }
        if (g_zoomHook) {
            HyprlandAPI::removeFunctionHook(g_handle, g_zoomHook);
            g_zoomHook = nullptr;
        }
        g_zoom.clear();
        forgetCaptureClients();
    }

    void forgetCaptureClients() {
        g_clientCache.clear();
        g_resolvedPaths.clear();
        g_commWarned.clear();
    }

    void onMonitorRemoved(const PHLMONITOR& mon) {
        if (!mon)
            return;
        g_zoom.erase(mon->m_id);
        nsc_forget_monitor(mon->m_id);
    }

    bool hooked() {
        return g_hook != nullptr;
    }

    std::optional<CBox> zoomBox(const PHLMONITOR& mon) {
        const auto it = g_zoom.find(mon->m_id);
        return it == g_zoom.end() ? std::nullopt : std::optional{it->second.box};
    }

} // namespace nsc
