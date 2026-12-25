/*
 * noshare-cover: public API for other Hyprland plugins.
 *
 * Why: a window overlay plugin (e.g. gloview) draws previews of no_screen_share
 * windows into its own frame. noshare-cover only hides the window itself in the
 * screencast, so the preview would leak. Through this API a plugin says "cover
 * this area too", either in black or with that window's cover.
 *
 * Usage: include this header only, nothing to link:
 *
 *     #include "noshare_cover_api.h"
 *
 *     static noshare_cover_api g_nsc;          // in PLUGIN_INIT or later:
 *     for (auto* p : g_pPluginSystem->getAllPlugins())
 *         if (noshare_cover_bind_handle(&g_nsc, p->m_handle) == 0 && g_nsc.set_gone_callback) {
 *             g_client = g_nsc.register_client("gloview");
 *             g_nsc.set_gone_callback(g_client, on_gone, NULL);   // forget g_nsc and g_client there
 *         }
 *
 *     // every overlay frame (or when tiles move), per monitor:
 *     noshare_cover_rect r[] = {{x, y, w, h, rounding, window_address, NOSHARE_COVER_FILL_WINDOW}};
 *     g_nsc.set_rects(g_client, monitor_id, r, 1);
 *
 *     // an overlay over the whole monitor, windows and all (if g_nsc.set_overlay is there),
 *     // in every frame it is drawn into:
 *     g_nsc.set_overlay(g_client, monitor_id, r, 1);
 *
 *     // windows that lie over hidden ones on it: g_nsc.set_tiles, see noshare_cover_tile.
 *
 *     // overlay closed:             g_nsc.set_rects(g_client, monitor_id, NULL, 0);
 *     // unloading your plugin:      g_nsc.unregister_client(g_client); noshare_cover_unbind(&g_nsc);
 *
 * Coordinates are global logical layout pixels (same space as window position
 * and size). noshare-cover subtracts the monitor position, multiplies by scale
 * and accounts for the capture region itself. Rects persist until replaced.
 *
 * Why bind via dl_iterate_phdr: Hyprland loads plugins with RTLD_LOCAL, so
 * dlsym(RTLD_DEFAULT, ...) can't see their symbols. From C, define _GNU_SOURCE before
 * any system header (C++ compilers define it already).
 */
#ifndef NOSHARE_COVER_API_H
#define NOSHARE_COVER_API_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define NOSHARE_COVER_API_VERSION 2

enum {
    NOSHARE_COVER_FILL_BLACK  = 0,
    /* Cover of `window` (per its rules or the global one). No window/cover: black. */
    NOSHARE_COVER_FILL_WINDOW = 1,
    /* Tiles only. No cover: `window` itself is seen here, over the tiles before it. */
    NOSHARE_COVER_TILE_WINDOW = 2,
};

enum {
    /* Nothing below the window shows through it on your picture. */
    NOSHARE_COVER_TILE_OPAQUE = 1,
    /* It has its border there. */
    NOSHARE_COVER_TILE_BORDER = 2,
};

typedef struct {
    double   x, y, w, h;
    double   rounding;
    uint64_t window; /* window address, as `address` in `hyprctl clients -j`; 0 = none */
    uint32_t fill;   /* NOSHARE_COVER_FILL_* */
} noshare_cover_rect;

/* A window on your picture, for set_tiles. List them bottom to top. The covers of hidden windows
 * then go under what lies over them: an opaque window stays as you drew it, a translucent one is
 * drawn again over the cover.
 * A window that is not hidden: fill NOSHARE_COVER_TILE_WINDOW, and the whole place of the
 * window, even where your picture cuts it off (it is only drawn over covers). A hidden one: its
 * cover's rect, cut off where your picture ends, and after it the window as above, for clients
 * that may see it. */
typedef struct {
    noshare_cover_rect rect;
    uint32_t           group;      /* tiles of a group lie on one another, and come together in the
                                    * list; those of group 0 lie on everything before them */
    uint32_t           flags;      /* NOSHARE_COVER_TILE_* */
    double             brightness; /* 1: as it is, 0: black. The same for all of a group */
} noshare_cover_tile;

typedef struct {
    uint32_t version; /* as reported by the plugin */
    void*    handle;  /* RTLD_NOLOAD reference, closed in noshare_cover_unbind */

    /* v2 */
    uint64_t (*register_client)(const char* name);
    void (*unregister_client)(uint64_t client);
    bool (*set_rects)(uint64_t client, int monitor_id, const noshare_cover_rect* rects, size_t count);
    bool (*clear_client_rects)(uint64_t client);

    /* v2, optional (NULL in older builds): "going away". The callback fires when
     * noshare-cover unloads, after its renderMonitor hook is removed: drop all pointers
     * from here, renderMonitor is free. With a callback set you can release the handle
     * right away (noshare_cover_drop_handle) so it doesn't block noshare-cover unload. */
    bool (*set_gone_callback)(uint64_t client, void (*cb)(void* user), void* user);

    /* v2, optional (NULL in older builds): set_rects for a client whose picture fills the
     * monitor and lies over every window there, like an open overview. Nobody sees the
     * windows then, so they get no covers at their own places, which would lie on top of
     * your picture; only your rects do, and layers as ever. Whatever of a hidden window you
     * show without a rect is in the capture.
     *
     * It is about the picture that is being drawn. Call it at RENDER_POST_WINDOWS, where you
     * add your picture, every time that stage comes: a capture may draw the monitor once more
     * for itself. The rects stay until they are replaced, but the next picture starts without
     * the overlay, and the windows are covered again unless you say otherwise. */
    bool (*set_overlay)(uint64_t client, int monitor_id, const noshare_cover_rect* rects, size_t count);

    /* v2, optional (NULL in older builds): set_overlay that also knows what lies over the hidden
     * windows. With set_overlay their covers lie over everything on your picture. */
    bool (*set_tiles)(uint64_t client, int monitor_id, const noshare_cover_tile* tiles, size_t count);

    /* v2, optional (NULL in older builds): whether captures are covered at all right now. Not
     * so while another plugin holds the function that noshare-cover hooks. */
    bool (*active)(void);

    /* v1, kept for compatibility */
    void (*clear_extra_rects)(void);
    void (*add_extra_rect)(int monitor_id, double x, double y, double w, double h, double rounding);
} noshare_cover_api;

#if defined(__linux__) && !defined(NOSHARE_COVER_NO_BINDER)

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#include <link.h>
#include <string.h>

/* The skip-th loaded object with "noshare-cover" in its path. */
typedef struct {
    const char* path;
    size_t      skip;
} noshare_cover__search;

static int noshare_cover__find(struct dl_phdr_info* info, size_t size, void* data) {
    noshare_cover__search* search = (noshare_cover__search*)data;
    (void)size;
    if (!info->dlpi_name || !strstr(info->dlpi_name, "noshare-cover"))
        return 0;
    if (search->skip) {
        search->skip--;
        return 0;
    }
    search->path = info->dlpi_name;
    return 1;
}

/* Fills everything but the handle. */
static inline int noshare_cover__fill(noshare_cover_api* api, void* h) {
#define NOSHARE_COVER__SYM(field, name) *(void**)(&api->field) = dlsym(h, name)
    NOSHARE_COVER__SYM(clear_extra_rects, "noshare_cover_clear_extra_rects");
    NOSHARE_COVER__SYM(add_extra_rect, "noshare_cover_add_extra_rect");

    uint32_t (*version)(void) = NULL;
    *(void**)(&version)       = dlsym(h, "noshare_cover_api_version");
    /* every version exports add_extra_rect (v1), v2 on api_version too */
    if (!version && !api->add_extra_rect)
        return 1;
    api->version = version ? version() : 1;
    if (api->version < 2)
        return 2;

    NOSHARE_COVER__SYM(register_client, "noshare_cover_register_client");
    NOSHARE_COVER__SYM(unregister_client, "noshare_cover_unregister_client");
    NOSHARE_COVER__SYM(set_rects, "noshare_cover_set_rects");
    NOSHARE_COVER__SYM(clear_client_rects, "noshare_cover_clear_client_rects");
    NOSHARE_COVER__SYM(set_gone_callback, "noshare_cover_set_gone_callback");
    NOSHARE_COVER__SYM(set_overlay, "noshare_cover_set_overlay");
    NOSHARE_COVER__SYM(set_tiles, "noshare_cover_set_tiles");
    NOSHARE_COVER__SYM(active, "noshare_cover_active");
#undef NOSHARE_COVER__SYM

    return (api->register_client && api->unregister_client && api->set_rects && api->clear_client_rects) ? 0 : 2;
}

/*
 * Bind the functions of the plugin that was opened as `plugin` (CPlugin::m_handle, for each of
 * g_pPluginSystem->getAllPlugins()). The sure way: noshare-cover may stay in memory after it
 * was unloaded, and a search (noshare_cover_bind) can't tell such a copy from the one that
 * runs. 0: ok (v2 available); 1: not noshare-cover; 2: old version without v2. Holds nothing:
 * api->handle stays NULL, so set_gone_callback is a must.
 */
static inline int noshare_cover_bind_handle(noshare_cover_api* api, void* plugin) {
    if (!api)
        return 1;
    memset(api, 0, sizeof *api);
    return plugin ? noshare_cover__fill(api, plugin) : 1;
}

/*
 * Find the loaded noshare-cover and bind its functions.
 * 0: ok (v2 available); 1: plugin not loaded; 2: old version without v2
 * (v1 functions are still filled in if present); 3: dlopen failed.
 *
 * Every loaded object with "noshare-cover" in its path is a candidate (another plugin built
 * in a directory of that name, say). Of those that export the API the last one loaded is
 * taken: after an update the previous copy may still be in memory, before it. That is a
 * guess: a copy that was unloaded may as well be the last one. Prefer noshare_cover_bind_handle.
 */
static inline int noshare_cover_bind(noshare_cover_api* api) {
    void*  found  = NULL;
    int    failed = 0;
    size_t skip;

    if (!api)
        return 1;

    memset(api, 0, sizeof *api);

    for (skip = 0;; ++skip) {
        noshare_cover__search search = {NULL, skip};
        void*                 h;
        dl_iterate_phdr(noshare_cover__find, &search);
        if (!search.path)
            break;
        h = dlopen(search.path, RTLD_LAZY | RTLD_NOLOAD);
        if (!h) {
            failed = 1;
            continue;
        }
        if (dlsym(h, "noshare_cover_add_extra_rect") || dlsym(h, "noshare_cover_api_version")) {
            void* const earlier = found;
            found               = h;
            h                   = earlier;
        }
        if (h)
            dlclose(h);
    }
    if (!found)
        return failed ? 3 : 1;
    api->handle = found;
    return noshare_cover__fill(api, found);
}

/* Release the RTLD_NOLOAD reference but keep the pointers. Only together with
 * set_gone_callback: without it the pointers dangle after noshare-cover unloads. Don't
 * hold the handle longer than needed: while it's open, dlclose can't unload noshare-cover. */
static inline void noshare_cover_drop_handle(noshare_cover_api* api) {
    if (!api)
        return;
    if (api->handle)
        dlclose(api->handle);
    api->handle = NULL;
}

static inline void noshare_cover_unbind(noshare_cover_api* api) {
    if (!api)
        return;
    if (api->handle)
        dlclose(api->handle);
    memset(api, 0, sizeof *api);
}

#endif /* __linux__ */

#endif
