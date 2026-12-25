// Plugin entry points, the public API for other plugins, and Hyprland's events.

#include "shim.hpp"
#include "paint_nv12.hpp"

#include <array>
#include <cstdlib>
#include <stdexcept>
#include <utility>

#include "config/ConfigValue.hpp"
#include "desktop/state/LayerState.hpp"
#include "desktop/state/WindowState.hpp"
#include "event/EventBus.hpp"
#include "plugins/PluginAPI.hpp"

namespace nsc {

    namespace {

        // push settings to the core right after every config reload so invalid config is
        // notified immediately (the core no longer opens decoders until capture starts)
        CHyprSignalListener g_onReload;
        // window/layer close: start the closing cover right when Hyprland unmaps it
        CHyprSignalListener g_onWindowClose;
        CHyprSignalListener g_onLayerClose;
        CHyprSignalListener g_onWindowOpen;
        CHyprSignalListener g_onWindowRules;
        CHyprSignalListener g_onLayerOpen;
        CHyprSignalListener g_onLayerRules;
        CHyprSignalListener g_onScreenshareState;
        CHyprSignalListener g_onMonitorRemoved;
        CHyprSignalListener g_onRender;

        // Kept in main.cpp (which already instantiates std::format for PluginAPI) so
        // config.cpp doesn't pay for CConfigValue's RASSERT/std::format template bloat.
        std::optional<CConfigValue<Config::INTEGER>> g_cfgBlurEnabled;
        std::optional<CConfigValue<Config::INTEGER>> g_cfgBlurSize;
        std::optional<CConfigValue<Config::INTEGER>> g_cfgBlurPasses;

        // Everything PLUGIN_EXIT undoes. Also run when PLUGIN_INIT throws: Hyprland then
        // unloads the plugin with eject=true and does NOT call PLUGIN_EXIT, so anything
        // registered before the throw (signal listeners, timers, rule effects) would be left
        // pointing into an unloaded .so and crash the compositor on the next config reload.
        void cleanupAll() {
            g_onReload.reset();
            g_onWindowClose.reset();
            g_onLayerClose.reset();
            g_onWindowOpen.reset();
            g_onWindowRules.reset();
            g_onLayerOpen.reset();
            g_onLayerRules.reset();
            g_onScreenshareState.reset();
            g_onMonitorRemoved.reset();
            g_onRender.reset();
            removeHooks();
            unwrapHyprctl();
            releaseClosing();
            // API clients (gloview) drop our pointers and may take over renderMonitor.
            nsc_api_notify_gone();
            releasePaint();
            nv12::releaseAll();
            nsc_shutdown(); // stops and joins decode threads, clears extra rects
            g_cfgBlurEnabled.reset();
            g_cfgBlurSize.reset();
            g_cfgBlurPasses.reset();
            unregisterConfig();
            g_handle = nullptr;
            if (g_trace)
                std::fclose(std::exchange(g_trace, nullptr));
        }

        PLUGIN_DESCRIPTION_INFO initImpl(HANDLE handle) {
            g_handle = handle;
            const PLUGIN_DESCRIPTION_INFO info{"noshare-cover", "image or video instead of the no_screen_share black box", "MoonTiwzy", NSC_VERSION};

            // A plugin built against other headers reads wrong field offsets and
            // crashes the compositor. Bail out right away: Hyprland catches the exception,
            // unloads the plugin and shows the reason.
            const std::string running{__hyprland_api_get_hash()};
            const std::string built{__hyprland_api_get_client_hash()};
            if (running != built) {
                const std::string why = "noshare-cover: built for Hyprland " + built.substr(0, 7) + ", running " + running.substr(0, 7) +
                    ". Rebuild against the running Hyprland (hyprpm update; on Nix use programs.noshare-cover.enable)";
                notify(why, 15000);
                throw std::runtime_error(why);
            }

            if (!nsc_init())
                throw std::runtime_error("noshare-cover: core init failed");

            registerConfig();
            g_cfgBlurEnabled.emplace("decoration:blur:enabled");
            g_cfgBlurSize.emplace("decoration:blur:size");
            g_cfgBlurPasses.emplace("decoration:blur:passes");
            if (nv12::supported()) {
                const auto mods = nv12::queryDmaBufModifiers();
                nsc_set_nv12_modifiers(mods.data(), mods.size());
                const auto uuids = nv12::queryGlUuids();
                if (uuids.valid)
                    nsc_set_gl_uuids(uuids.driver.data(), uuids.devices.empty() ? nullptr : uuids.devices[0].data(), uuids.devices.size());
            }

            g_onWindowClose = Event::bus()->m_events.window.close.listen([](PHLWINDOW w) { onWindowClose(w); });
            g_onLayerClose  = Event::bus()->m_events.layer.closed.listen([](PHLLS l) { onLayerClose(l); });
            // rules (re)applied: note whether hidden (for hold on unhide), and prewarm only
            // while capturing (see closing.cpp)
            const auto onWindow = [](PHLWINDOW w) { onWindowEvent(w); };
            const auto onLayer  = [](PHLLS l) { onLayerEvent(l); };
            g_onWindowOpen       = Event::bus()->m_events.window.open.listen(onWindow);
            g_onWindowRules      = Event::bus()->m_events.window.updateRules.listen(onWindow);
            g_onLayerOpen        = Event::bus()->m_events.layer.opened.listen(onLayer);
            g_onLayerRules       = Event::bus()->m_events.layer.updateRules.listen(onLayer);
            g_onScreenshareState = Event::bus()->m_events.screenshare.state.listen([](bool started, uint8_t, const std::string&) { onScreenshareState(started); });
            g_onMonitorRemoved   = Event::bus()->m_events.monitor.removed.listen([](PHLMONITOR mon) {
                if (mon)
                    onMonitorRemoved(mon);
            });
            // An overlay of another plugin (set_overlay) is on the picture it was said for. A
            // frame without damage draws none: the picture on the monitor stays, and so does it.
            g_onRender = Event::bus()->m_events.render.stage.listen([](const Event::SRenderStageEvent& e) {
                if (e.stage == RENDER_BEGIN && e.monitor && e.context && (e.monitor->m_solitaryClient || !e.context->get().m_data.finalDamage.empty()))
                    nsc_end_overlays(e.monitor->m_id);
            });
            // windows already open when the plugin loads (hyprpm reload, config reload)
            if (const auto& ws = Desktop::windowState()) {
                for (const auto& w : ws->windows())
                    onWindow(w);
            }
            if (const auto& ls = Desktop::layerState()) {
                for (const auto& l : ls->layers())
                    onLayer(l);
            }

            g_onReload = Event::bus()->m_events.config.reloaded.listen([] {
                forgetCaptureClients();
                pushSettings();
                drainNotifications();
            });

            wrapHyprctl();

            // last: from here on screencast frames go through the plugin
            installHooks();
            return info;
        }

    } // namespace

    HANDLE         g_handle = nullptr;

    void notify(const std::string& msg, float time) {
        if (g_handle)
            HyprlandAPI::addNotification(g_handle, msg, CHyprColor{1.F, 0.2F, 0.2F, 1.F}, time);
    }

    // NOSHARE_COVER_DEBUG=<file>: step-by-step trace (for debugging on someone else's machine)
    FILE* g_trace = [] {
        const char* v = std::getenv("NOSHARE_COVER_DEBUG");
        return v && *v ? std::fopen(v, "a") : nullptr;
    }();

    bool blurEnabled() {
        return g_cfgBlurEnabled && g_cfgBlurEnabled->good() && **g_cfgBlurEnabled != 0;
    }

    int blurSize() {
        if (!g_cfgBlurSize || !g_cfgBlurSize->good())
            return 0;
        if (g_cfgBlurPasses && g_cfgBlurPasses->good() && **g_cfgBlurPasses <= 0)
            return 0;
        return static_cast<int>(**g_cfgBlurSize);
    }

    void drainNotifications() {
        std::array<char, 1024> buf{};
        while (const size_t n = nsc_take_notification(buf.data(), buf.size())) {
            std::string msg(buf.data(), n);
            if (n >= buf.size() - 4)
                msg += "...";
            notify(msg);
        }
    }

} // namespace nsc

using namespace nsc;

// Public ABI for other plugins (include/noshare_cover_api.h). The Rust archive
// is linked hidden, so the symbols are exported here via thin wrappers.
#define NSC_PUBLIC extern "C" __attribute__((visibility("default")))
NSC_PUBLIC uint32_t noshare_cover_api_version() {
    return nsc_api_api_version();
}
NSC_PUBLIC uint64_t noshare_cover_register_client(const char* name) {
    return nsc_api_register_client(name);
}
NSC_PUBLIC void noshare_cover_unregister_client(uint64_t client) {
    nsc_api_unregister_client(client);
}
NSC_PUBLIC bool noshare_cover_set_rects(uint64_t client, int monitor_id, const noshare_cover_rect* rects, size_t count) {
    return nsc_api_set_rects(client, monitor_id, rects, count);
}
NSC_PUBLIC bool noshare_cover_set_overlay(uint64_t client, int monitor_id, const noshare_cover_rect* rects, size_t count) {
    return nsc_api_set_overlay(client, monitor_id, rects, count);
}
NSC_PUBLIC bool noshare_cover_set_tiles(uint64_t client, int monitor_id, const noshare_cover_tile* tiles, size_t count) {
    return nsc_api_set_tiles(client, monitor_id, tiles, count);
}
NSC_PUBLIC bool noshare_cover_active() {
    return hooked();
}
NSC_PUBLIC bool noshare_cover_clear_client_rects(uint64_t client) {
    return nsc_api_clear_client_rects(client);
}
NSC_PUBLIC void noshare_cover_clear_extra_rects() {
    nsc_api_clear_extra_rects();
}
NSC_PUBLIC void noshare_cover_add_extra_rect(int monitor_id, double x, double y, double w, double h, double rounding) {
    nsc_api_add_extra_rect(monitor_id, x, y, w, h, rounding);
}

NSC_PUBLIC bool noshare_cover_set_gone_callback(uint64_t client, void (*cb)(void*), void* user) {
    return nsc_api_set_gone_callback(client, cb, user);
}

APICALL EXPORT std::string PLUGIN_API_VERSION() {
    return HYPRLAND_API_VERSION;
}

APICALL EXPORT PLUGIN_DESCRIPTION_INFO PLUGIN_INIT(HANDLE handle) {
    try {
        return initImpl(handle);
    } catch (...) {
        cleanupAll();
        throw;
    }
}

APICALL EXPORT void PLUGIN_EXIT() {
    cleanupAll();
}
