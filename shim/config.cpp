// Config values, window and layer rule effects, and what the rules of a surface ask for.

#include "shim.hpp"
#include "paint_nv12.hpp"

#include <array>
#include <charconv>
#include <sys/stat.h>
#include <tuple>
#include <utility>

#include "Compositor.hpp"
#include "desktop/rule/Engine.hpp"
#include "desktop/rule/layerRule/LayerRule.hpp"
#include "desktop/rule/windowRule/WindowRule.hpp"
#include "plugins/PluginAPI.hpp"

namespace nsc {

    namespace {

        using EffectId = Desktop::Rule::CWindowRuleEffectContainer::storageType;

        // Rule effects. Upstream's Lua config passes only flat fields to plugins
        // (string/bool/number, tables are rejected), so the primary names are plain
        // Lua identifiers, no wrappers around hl.window_rule:
        //   hl.window_rule({ match = {...}, no_screen_share = true,
        //                    no_screen_share_cover = "~/x.mp4", no_screen_share_cover_speed = 1.5 })
        // Colon names come from the original plugin, so old configs keep working.
        enum eField : uint8_t { FIELD_PATH, FIELD_SPEED, FIELD_LOOP, FIELD_HOLD, FIELD_FPS, FIELD_SHOW_TO, FIELD_HIDE_FROM };

        struct SEffect {
            const char* name;
            eField      field;
            EffectId    id = 0;
        };

        std::array<SEffect, 11> g_effects = {{
            {"no_screen_share_cover", FIELD_PATH},
            {"no_screen_share_cover_speed", FIELD_SPEED},
            {"no_screen_share_cover_loop", FIELD_LOOP},
            {"no_screen_share_cover_hold", FIELD_HOLD},
            {"no_screen_share_cover_fps", FIELD_FPS},
            {"no_screen_share_show_to", FIELD_SHOW_TO},
            {"no_screen_share_hide_from", FIELD_HIDE_FROM},
            {"no_screen_share_cover:path_cover", FIELD_PATH},
            {"no_screen_share_cover:speed", FIELD_SPEED},
            {"no_screen_share_cover:loop", FIELD_LOOP},
            {"no_screen_share_cover:fps", FIELD_FPS},
        }};

        // Same fields for layer rules (bars, launchers and other layer-shell surfaces):
        //   hl.layer_rule({ match = { namespace = "waybar" }, no_screen_share = true, no_screen_share_cover = "~/x.png" })
        std::array<SEffect, 11> g_layerEffects = {{
            {"no_screen_share_cover", FIELD_PATH},
            {"no_screen_share_cover_speed", FIELD_SPEED},
            {"no_screen_share_cover_loop", FIELD_LOOP},
            {"no_screen_share_cover_hold", FIELD_HOLD},
            {"no_screen_share_cover_fps", FIELD_FPS},
            {"no_screen_share_show_to", FIELD_SHOW_TO},
            {"no_screen_share_hide_from", FIELD_HIDE_FROM},
            {"no_screen_share_cover:path_cover", FIELD_PATH},
            {"no_screen_share_cover:speed", FIELD_SPEED},
            {"no_screen_share_cover:loop", FIELD_LOOP},
            {"no_screen_share_cover:fps", FIELD_FPS},
        }};

        // See CRuleCache: by surface address, for the capture frame being drawn.
        std::unordered_map<uintptr_t, SRuleValues> g_ruleCache;
        bool                                       g_ruleCacheOn = false;

        // What the core was last given (see pushSettings).
        struct SPushed {
            std::string path, backend, gpu, optimizeCacheDir;
            bool        noFile   = false; // path is cleared then: "" and "blur" differ only here
            bool        cpuNv12  = false;
            bool        optimize = true;
            bool        loop     = true;
            uint16_t    maxFps   = 0;
            double      speed    = 1.0;
            uint64_t    dev      = 0;
            bool        operator==(const SPushed&) const = default;
        };
        std::optional<SPushed>                g_pushed;
        std::chrono::steady_clock::time_point g_pushedAt;
        bool                                  g_nv12ModsSent = false;
        bool                                  g_glUuidsSent  = false;
        uint8_t                               g_glUuidsTries = 0;

        // The GPU the compositor draws with, as the device number of its DRM node (0:
        // unknown). A video decoded on that GPU is shown straight from video memory, unless
        // its stream names the BT.2020 matrix.
        uint64_t compositorDev() {
            if (!g_pCompositor)
                return 0;
            for (const int fd : {g_pCompositor->m_drmRenderNode.fd, g_pCompositor->m_drm.fd}) {
                struct stat st {};
                if (fd >= 0 && fstat(fd, &st) == 0 && S_ISCHR(st.st_mode))
                    return st.st_rdev;
            }
            return 0;
        }

        void assignField(SRuleValues& out, eField field, const std::string& raw) {
            switch (field) {
                case FIELD_PATH: out.path = raw; break;
                case FIELD_SPEED: out.speed = raw; break;
                case FIELD_LOOP: out.loop = raw; break;
                case FIELD_HOLD: out.hold = raw; break;
                case FIELD_FPS: out.fps = raw; break;
                case FIELD_SHOW_TO: out.showTo = raw; break;
                case FIELD_HIDE_FROM: out.hideFrom = raw; break;
            }
        }

        template <size_t N>
        bool hasAnyEffect(const std::unordered_set<EffectId>& set, const std::array<SEffect, N>& ids) {
            for (const auto& fx : ids)
                if (fx.id && set.contains(fx.id))
                    return true;
            return false;
        }

        // Slow fallback when both a modern key and its legacy colon alias are set on the
        // same surface: evaluates matching rules in order so the last matching rule wins.
        template <class RuleT, class TargetT, size_t N>
        SRuleValues collectRuleValuesSlow(const TargetT& target, Desktop::Rule::eRuleType type, const std::array<SEffect, N>& ids) {
            SRuleValues out;
            const auto& engine = Desktop::Rule::ruleEngine();
            if (!engine)
                return out;
            for (const auto& rule : engine->rules()) {
                if (!rule || rule->type() != type)
                    continue;
                const auto typed = dynamicPointerCast<RuleT>(rule);
                // Filter by effect IDs before running regex matches on unrelated rules.
                if (!typed || !hasAnyEffect(typed->effectsSet(), ids) || !typed->matches(target))
                    continue;
                for (const auto& effect : typed->effects()) {
                    if (effect.raw.empty())
                        continue;
                    for (const auto& fx : ids) {
                        if (!fx.id || effect.key != fx.id)
                            continue;
                        assignField(out, fx.field, effect.raw);
                    }
                }
            }
            if (out.path)
                out.kind = coverKind(std::string_view{*out.path});
            return out;
        }

        // Fast O(1) lookup from Hyprland's own m_ruleApplicator->m_otherProps.props.
        // Falls back to collectRuleValuesSlow only if both modern and legacy alias keys
        // for the same field are simultaneously present on the surface.
        template <class RuleT, class TargetT, size_t N>
        SRuleValues collectRuleValues(const TargetT& target, Desktop::Rule::eRuleType type, const std::array<SEffect, N>& ids) {
            SRuleValues out;
            if (!target || !target->m_ruleApplicator)
                return out;
            const auto& props = target->m_ruleApplicator->m_otherProps.props;
            if (props.empty())
                return out;
            uint8_t seenFields = 0;
            for (const auto& fx : ids) {
                if (!fx.id)
                    continue;
                const auto it = props.find(fx.id);
                if (it == props.end() || !it->second || it->second->effect.empty())
                    continue;
                const uint8_t bit = static_cast<uint8_t>(1U << fx.field);
                if (seenFields & bit)
                    return collectRuleValuesSlow<RuleT>(target, type, ids);
                seenFields |= bit;
                assignField(out, fx.field, it->second->effect);
            }
            if (out.path)
                out.kind = coverKind(std::string_view{*out.path});
            return out;
        }

        bool iequalsLowerAscii(std::string_view value, std::string_view lowerWord) {
            if (value.size() != lowerWord.size())
                return false;
            for (size_t i = 0; i < value.size(); ++i) {
                unsigned char c = static_cast<unsigned char>(value[i]);
                if (c >= 'A' && c <= 'Z')
                    c = static_cast<unsigned char>(c + ('a' - 'A'));
                if (c != static_cast<unsigned char>(lowerWord[i]))
                    return false;
            }
            return true;
        }

        // A surface's rules: the ones it is held with, the ones already collected for this
        // frame, or collected now.
        template <class V, class F>
        SRuleValues rulesOf(const V& v, const F& collect) {
            const auto key = reinterpret_cast<uintptr_t>(v.get());
            if (const auto it = g_heldRules.find(key); it != g_heldRules.end())
                return it->second;
            if (!g_ruleCacheOn)
                return collect();
            const auto [it, fresh] = g_ruleCache.try_emplace(key);
            if (fresh)
                it->second = collect();
            return it->second;
        }

        template <typename T, typename... Args>
        SP<T> makeValue(const char* name, const char* desc, Args&&... def) {
            auto v = Config::Values::makeConfigValue<T>(name, desc, std::forward<Args>(def)...);
            if (!v || !HyprlandAPI::addConfigValueV2(g_handle, v))
                notify(std::string("noshare-cover: failed to register config value ") + name, 5000);
            return v;
        }

    } // namespace

    SP<Config::Values::CStringValue> g_cfgPath;
    SP<Config::Values::CBoolValue>   g_cfgLoop;
    SP<Config::Values::CFloatValue>  g_cfgSpeed;
    SP<Config::Values::CIntValue>    g_cfgFps;
    SP<Config::Values::CStringValue> g_cfgBackend;
    SP<Config::Values::CStringValue> g_cfgGpu;
    SP<Config::Values::CBoolValue>   g_cfgOptimize;
    SP<Config::Values::CStringValue> g_cfgOptimizeCacheDir;
    SP<Config::Values::CIntValue>    g_cfgCloseHold;
    SP<Config::Values::CStringValue> g_cfgShowTo;
    SP<Config::Values::CStringValue> g_cfgHideFrom;
    SP<Config::Values::CBoolValue>   g_cfgCursorOverCovers;

    SCoverKind coverKind(std::string_view value) {
        const auto trim = [](std::string_view v) {
            const auto start = v.find_first_not_of(" \t");
            return start == std::string_view::npos ? std::string_view{} : v.substr(start, v.find_last_not_of(" \t") - start + 1);
        };
        value                 = trim(value);
        const auto       end  = std::min(value.find_first_of(" \t"), value.size());
        const auto       rest = trim(value.substr(end));
        const auto       word = value.substr(0, end);

        constexpr std::array<std::tuple<std::string_view, SCoverKind::eKind, int>, 3> WORDS = {{
            {"transparent", SCoverKind::TRANSPARENT, 0},
            {"blur", SCoverKind::BLUR, 24},
            {"pixelate", SCoverKind::PIXELATE, 20},
        }};
        for (const auto& [name, kind, def] : WORDS) {
            if (!iequalsLowerAscii(word, name))
                continue;
            if (rest.empty())
                return {kind, def};
            // "blur 40", and "blur 40.5" or "blur 1e9" too: the strength is whole and has limits.
            // from_chars also takes "nan" and "inf", which are no strength.
            double n = 0;
            if (kind != SCoverKind::TRANSPARENT && std::from_chars(rest.data(), rest.data() + rest.size(), n) == std::from_chars_result{rest.data() + rest.size(), std::errc{}} &&
                std::isfinite(n))
                return {kind, int(std::clamp(std::round(n), 2.0, 512.0))};
        }
        return {}; // a file, even if it happens to be called "blur x"
    }

    void pushSettings() {
        const bool cpuNv12 = nv12::supported();
        if (!g_nv12ModsSent && cpuNv12) {
            const auto mods = nv12::queryDmaBufModifiers();
            nsc_set_nv12_modifiers(mods.data(), mods.size());
            g_nv12ModsSent = true;
        }
        if (!g_glUuidsSent && cpuNv12) {
            const auto uuids = nv12::queryGlUuids();
            if (uuids.valid) {
                nsc_set_gl_uuids(uuids.driver.data(), uuids.devices.empty() ? nullptr : uuids.devices[0].data(), uuids.devices.size());
                g_glUuidsSent = true;
            } else if (++g_glUuidsTries >= 4) {
                g_glUuidsSent = true;
            }
        }
        SPushed now{
            .path             = g_cfgPath ? g_cfgPath->value() : std::string{},
            .backend          = g_cfgBackend ? g_cfgBackend->value() : std::string{"auto"},
            .gpu              = g_cfgGpu ? g_cfgGpu->value() : std::string{},
            .optimizeCacheDir = g_cfgOptimizeCacheDir ? g_cfgOptimizeCacheDir->value() : std::string{},
            .cpuNv12          = cpuNv12,
            .optimize         = g_cfgOptimize ? g_cfgOptimize->value() : true,
            .loop             = g_cfgLoop ? g_cfgLoop->value() : true,
            .maxFps           = static_cast<uint16_t>(std::clamp<long long>(g_cfgFps ? g_cfgFps->value() : 0, 0, 240)),
            .speed            = g_cfgSpeed ? static_cast<double>(g_cfgSpeed->value()) : 1.0,
            .dev              = g_pushed && g_pushed->dev ? g_pushed->dev : compositorDev(), // the same for the whole session
        };
        // the core never gets the words: such surfaces are never resolved, and the core
        // must not open the default file in their place
        now.noFile = coverKind(now.path).kind != SCoverKind::MEDIA;
        if (now.noFile)
            now.path.clear();

        // This runs on capture frames, and nearly always nothing changed: skip the FFI call.
        // Only when path_cover is unset (and not an effect keyword) do we re-push at 1 Hz so
        // the core can notice a default cover file appearing in ~/.config/hypr.
        const auto at              = std::chrono::steady_clock::now();
        const bool watchDefaultDir = now.path.empty() && !now.noFile;
        if (g_pushed && *g_pushed == now && (!watchDefaultDir || at - g_pushedAt < std::chrono::seconds(1)))
            return;

        const nsc_settings s{
            .path_cover         = now.path.c_str(),
            .loop               = now.loop,
            .no_file            = now.noFile,
            .cpu_nv12           = now.cpuNv12,
            .optimize           = static_cast<uint8_t>(now.optimize ? 1 : 0),
            .max_fps            = now.maxFps,
            .speed              = now.speed,
            .backend            = now.backend.c_str(),
            .gpu_device         = now.gpu.c_str(),
            .render_dev         = now.dev,
            .optimize_cache_dir = now.optimizeCacheDir.c_str(),
        };
        nsc_set_settings(&s); // the core diffs against the previous settings and resets covers only on change
        g_pushed   = std::move(now);
        g_pushedAt = at;
    }

    SCoverKind coverKind(const SRuleValues& rules) {
        if (rules.kind)
            return *rules.kind;
        return coverKind(rules.path ? *rules.path : g_cfgPath ? g_cfgPath->value() : std::string{});
    }

    CRuleCache::CRuleCache() {
        g_ruleCache.clear();
        g_ruleCacheOn = true;
    }

    CRuleCache::~CRuleCache() {
        g_ruleCacheOn = false;
        g_ruleCache.clear();
    }

    bool transparentCover(const SRuleValues& rules) {
        return coverKind(rules).kind == SCoverKind::TRANSPARENT;
    }

    SRuleValues ruleValuesFor(const PHLWINDOW& w) {
        return rulesOf(w, [&] { return collectRuleValues<Desktop::Rule::CWindowRule>(w, Desktop::Rule::RULE_TYPE_WINDOW, g_effects); });
    }

    SRuleValues ruleValuesFor(const PHLLS& l) {
        return rulesOf(l, [&] { return collectRuleValues<Desktop::Rule::CLayerRule>(l, Desktop::Rule::RULE_TYPE_LAYER, g_layerEffects); });
    }

    std::chrono::milliseconds holdFor(const SRuleValues& rules) {
        long long ms = g_cfgCloseHold ? g_cfgCloseHold->value() : 0;
        if (rules.hold) {
            try {
                ms = std::stoll(*rules.hold);
            } catch (...) {}
        }
        return std::chrono::milliseconds(std::clamp<long long>(ms, 0, 60000));
    }

    std::string cfgString(const SP<Config::Values::CStringValue>& cfg) {
        return cfg ? cfg->value() : std::string{};
    }

    void registerConfig() {
        if (const auto& fx = Desktop::Rule::windowEffects()) {
            for (auto& e : g_effects)
                e.id = fx->registerEffect(e.name);
        }
        if (const auto& fx = Desktop::Rule::layerEffects()) {
            for (auto& e : g_layerEffects)
                e.id = fx->registerEffect(e.name);
        }

        g_cfgPath    = makeValue<Config::Values::CStringValue>("plugin:no_screen_share_cover:path_cover", "Default media for no_screen_share windows", Config::STRING{});
        g_cfgLoop    = makeValue<Config::Values::CBoolValue>("plugin:no_screen_share_cover:loop", "Loop gif and video", true);
        g_cfgSpeed   = makeValue<Config::Values::CFloatValue>("plugin:no_screen_share_cover:speed", "Playback speed for gif and video", 1.F);
        g_cfgFps     = makeValue<Config::Values::CIntValue>("plugin:no_screen_share_cover:fps", "Maximum cover frame rate in fps (0 = native)", Config::INTEGER{0});
        g_cfgBackend          = makeValue<Config::Values::CStringValue>("plugin:no_screen_share_cover:backend", "Video decode backend: auto, gpu or cpu", Config::STRING{"auto"});
        g_cfgGpu              = makeValue<Config::Values::CStringValue>("plugin:no_screen_share_cover:gpu_device", "Render node for GPU decode, empty = first one", Config::STRING{});
        g_cfgOptimize         = makeValue<Config::Values::CBoolValue>("plugin:no_screen_share_cover:optimize",
                                                                      "Automatically transcode heavy or suboptimal short video covers in the background", true);
        g_cfgOptimizeCacheDir = makeValue<Config::Values::CStringValue>("plugin:no_screen_share_cover:optimize_cache_dir",
                                                                        "Directory to cache optimized video covers across restarts (empty = RAM-only memfd)", Config::STRING{});
        g_cfgCloseHold = makeValue<Config::Values::CIntValue>("plugin:no_screen_share_cover:close_hold", "Keep the cover this many ms after a closed window's animation ends",
                                                              Config::INTEGER{0});
        g_cfgShowTo   = makeValue<Config::Values::CStringValue>("plugin:no_screen_share_cover:show_to",
                                                                "Capture clients (executable names or full paths) that see hidden windows as they are, e.g. \"grim, /usr/bin/obs\"", Config::STRING{});
        g_cfgHideFrom = makeValue<Config::Values::CStringValue>("plugin:no_screen_share_cover:hide_from",
                                                                "If set, hide only from these capture clients (executable names or full paths); everyone else sees everything", Config::STRING{});
        g_cfgCursorOverCovers = makeValue<Config::Values::CBoolValue>("plugin:no_screen_share_cover:cursor_over_covers",
                                                                      "Draw a software cursor that the capture shows over the covers too", true);
    }

    void unregisterConfig() {
        if (const auto& fx = Desktop::Rule::windowEffects()) {
            for (const auto& e : g_effects)
                if (e.id)
                    fx->unregisterEffect(e.id);
        }
        for (auto& e : g_effects)
            e.id = 0;
        if (const auto& fx = Desktop::Rule::layerEffects()) {
            for (const auto& e : g_layerEffects)
                if (e.id)
                    fx->unregisterEffect(e.id);
        }
        for (auto& e : g_layerEffects)
            e.id = 0;
        g_cfgPath.reset();
        g_cfgLoop.reset();
        g_cfgSpeed.reset();
        g_cfgFps.reset();
        g_cfgBackend.reset();
        g_cfgGpu.reset();
        g_cfgOptimize.reset();
        g_cfgOptimizeCacheDir.reset();
        g_cfgCloseHold.reset();
        g_cfgShowTo.reset();
        g_cfgHideFrom.reset();
        g_cfgCursorOverCovers.reset();
        g_nv12ModsSent = false;
        g_glUuidsSent  = false;
        g_glUuidsTries = 0;
        g_pushed.reset();
        g_ruleCache.clear();
    }

} // namespace nsc
