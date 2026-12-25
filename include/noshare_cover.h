/*
 * noshare-cover: boundary between the Rust core and the Hyprland C++ shim.
 * Implemented in src/ffi.rs, src/extra.rs and src/hyprctl.rs. Change them together.
 *
 * All functions are called from the Hyprland render thread. None of them throws
 * or panics across the boundary. Frame data (pixels, fd) lives until nsc_end_frame().
 */
#ifndef NOSHARE_COVER_H
#define NOSHARE_COVER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* public API types; the shim doesn't need the binder, it is this plugin */
#define NOSHARE_COVER_NO_BINDER
#include "noshare_cover_api.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char* path_cover;         /* "" = default file from ~/.config/hypr */
    bool        loop;
    bool        no_file;            /* path_cover is an effect, not a file: don't look for the default one */
    bool        cpu_nv12;           /* compositor supports direct GLES NV12 (R8+RG8) CPU covers */
    uint8_t     optimize;           /* non-zero = auto-optimize heavy video covers in background */
    uint16_t    max_fps;            /* 0 = native/unlimited, clamped to 0..=240 */
    double      speed;
    const char* backend;            /* "auto" | "gpu" | "cpu" | "vulkan" | "vaapi" | "nvdec" */
    const char* gpu_device;         /* "" = the compositor's GPU, or the first render node */
    uint64_t    render_dev;         /* st_rdev of the DRM node the compositor draws with, 0 = unknown */
    const char* optimize_cache_dir; /* NULL or "" = RAM-only memfd; non-empty = persistent cache dir */
} nsc_settings;

/* Overrides from a window rule (NULL = field not set), and the size the cover is drawn
 * at, in capture pixels (0 = at its own size): a video shown smaller than it is gets
 * decoded into smaller frames. */
typedef struct {
    const char* rule_path;
    const char* rule_speed;
    const char* rule_loop;
    uint32_t    width;
    uint32_t    height;
    const char* rule_fps;   /* NULL/"" = inherit global max_fps; "0" = unlimited; "1".."240" = cap */
} nsc_play_request;

enum {
    NSC_FRAME_NONE      = 0,
    NSC_FRAME_CPU       = 1, /* pixels: BGRA (AR24/XR24) or 2-plane NV12 (planes[0]=Y, planes[1]=UV) */
    NSC_FRAME_DMABUF    = 2, /* planes[]: do NOT close fd, the core owns it; EGL doesn't take ownership */
    NSC_FRAME_OPAQUE_FD = 3, /* 2-plane OPTIMAL NV12 via GL_EXT_memory_object_fd: planes[].stride=alloc_size, modifier=dedicated?1:0 */
};

enum {
    NSC_COLOR_MATRIX_BT601  = 0,
    NSC_COLOR_MATRIX_BT709  = 1,
    NSC_COLOR_MATRIX_BT2020 = 2,
};

enum {
    NSC_COLOR_RANGE_LIMITED = 0,
    NSC_COLOR_RANGE_FULL    = 1,
};

typedef struct {
    int32_t  fd;
    uint32_t offset;
    uint32_t stride;
} nsc_plane;

typedef struct {
    uint64_t       cover_id;     /* stable texture cache key */
    uint64_t       generation;   /* changed: update the texture */
    uint32_t       kind;
    uint32_t       width;
    uint32_t       height;
    uint32_t       stride;
    const uint8_t* pixels;
    uint32_t       fourcc;
    uint8_t        color_matrix; /* NSC_COLOR_MATRIX_* (0=BT.601, 1=BT.709, 2=BT.2020) */
    uint8_t        color_range;  /* NSC_COLOR_RANGE_* (0=limited, 1=full) */
    uint8_t        _pad0[2];
    uint64_t       modifier;
    uint32_t       plane_count;
    nsc_plane      planes[4];
    uint64_t       buffer_id; /* dmabuf: same number = same memory, import it once; 0 = unknown */
} nsc_frame;

/* Rect from another plugin (see noshare_cover_api.h), client already stripped. */
typedef struct {
    double   x, y, w, h, rounding;
    uint64_t window; /* window address to fill with its cover, 0 = none */
    uint32_t fill;   /* 0 = black, 1 = window cover, 2 = the window itself over the covers before it */
    uint32_t group;  /* what lies on what, see noshare_cover_tile */
    double   brightness;
    uint32_t flags; /* NOSHARE_COVER_TILE_* */
} nsc_extra_rect;

/* One window for nsc_annotate_clients. */
typedef struct {
    uint64_t    address;
    const char* rule_path; /* the rule's no_screen_share_cover, NULL = none */
    uint32_t    kind;      /* what covers it: 0 media, 1 transparent, 2 blur, 3 pixelate */
    int32_t     amount;    /* blur or pixelate size */
    bool        hidden;    /* no_screen_share applies to it */
} nsc_window_info;

/*
 * Struct layout is pinned by numbers on both sides: static_assert here, the
 * ffi::tests::abi_layout test in Rust. If they drift, the build or the test fails,
 * not Hyprland at runtime. Numbers are for LP64 (x86_64 / aarch64 Linux).
 */
#if defined(__LP64__)
#ifdef __cplusplus
#define NSC_ASSERT static_assert
#else
#define NSC_ASSERT _Static_assert
#endif
NSC_ASSERT(sizeof(nsc_frame) == 120 && offsetof(nsc_frame, buffer_id) == 112, "nsc_frame layout");
NSC_ASSERT(offsetof(nsc_frame, pixels) == 32 && offsetof(nsc_frame, fourcc) == 40 && offsetof(nsc_frame, color_matrix) == 44 &&
               offsetof(nsc_frame, color_range) == 45 && offsetof(nsc_frame, modifier) == 48 && offsetof(nsc_frame, planes) == 60,
           "nsc_frame offsets");
NSC_ASSERT(sizeof(nsc_plane) == 12, "nsc_plane layout");
NSC_ASSERT(sizeof(nsc_settings) == 56 && offsetof(nsc_settings, cpu_nv12) == 10 &&
               offsetof(nsc_settings, optimize) == 11 && offsetof(nsc_settings, max_fps) == 12 &&
               offsetof(nsc_settings, speed) == 16 && offsetof(nsc_settings, render_dev) == 40 &&
               offsetof(nsc_settings, optimize_cache_dir) == 48,
           "nsc_settings layout");
NSC_ASSERT(sizeof(nsc_play_request) == 40 && offsetof(nsc_play_request, width) == 24 && offsetof(nsc_play_request, rule_fps) == 32,
           "nsc_play_request layout");
NSC_ASSERT(sizeof(nsc_extra_rect) == 72 && offsetof(nsc_extra_rect, fill) == 48 && offsetof(nsc_extra_rect, brightness) == 56, "nsc_extra_rect layout");
NSC_ASSERT(sizeof(noshare_cover_rect) == 56 && offsetof(noshare_cover_rect, window) == 40, "noshare_cover_rect layout");
NSC_ASSERT(sizeof(noshare_cover_tile) == 72 && offsetof(noshare_cover_tile, group) == 56 && offsetof(noshare_cover_tile, brightness) == 64, "noshare_cover_tile layout");
NSC_ASSERT(sizeof(nsc_window_info) == 32 && offsetof(nsc_window_info, hidden) == 24, "nsc_window_info layout");
#undef NSC_ASSERT
#endif

bool     nsc_init(void);
void     nsc_shutdown(void);
void     nsc_set_settings(const nsc_settings* settings);
uint64_t nsc_epoch(void);
void     nsc_begin_frame(void);
/* Allow nsc_resolve in this frame to wait briefly for a cold cover's first frame
 * (first frame of a capture / single-shot screenshot). Cleared on nsc_end_frame. */
void     nsc_set_wait_first(bool wait);
/* false: nothing to draw. out->cover_id is set even then when the cover exists and only
 * has no frame yet. */
bool     nsc_resolve(const nsc_play_request* request, nsc_frame* out);
/* Microseconds until the cover has something new to show: 0 = now, -1 = no such cover or
 * permanently failed. A cover that doesn't change by itself (a still, a missing file) is
 * due when its file is looked at next: asking is what looks at it on a still screen. Asked
 * by the id it had before its file was opened again, it is 0 (that box shows the earlier
 * picture). Asking also keeps a video decoding between two frames. */
int64_t  nsc_next_frame_us(uint64_t cover_id);
void     nsc_prewarm(const nsc_play_request* request);
void     nsc_end_frame(void);
/* Evict unused covers (or all covers when force is true) and reap retired workers.
 * Returns true if any covers or background load/close workers still remain. */
bool     nsc_gc(bool force);
/* A NSC_FRAME_DMABUF frame of this cover couldn't be imported: it sends pixels from now on. */
void     nsc_refuse_video_memory(uint64_t cover_id);
/* A NSC_FRAME_CPU NV12 frame of this cover couldn't be drawn via the NV12 shader: send BGRA8. */
void     nsc_refuse_cpu_nv12(uint64_t cover_id);
/* DRM format modifiers supported by EGL for both DRM_FORMAT_R8 and DRM_FORMAT_GR88. */
void     nsc_set_nv12_modifiers(const uint64_t* mods, size_t count);
/* Compositor GL driver UUID (16 bytes) and device UUIDs (device_count * 16 bytes) for
 * VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT interop matching. */
void     nsc_set_gl_uuids(const uint8_t* driver_uuid, const uint8_t* device_uuids, size_t device_count);
/* Drain DMA-BUF buffer_ids destroyed by GPU decoders so the shim drops their EGLImages. */
size_t   nsc_take_evicted_buffers(uint64_t* out_ids, size_t cap);
/* Pin cover_id's DMA-BUF frame from the current render pass until GLsync finishes. */
uint64_t nsc_defer_dmabuf_release(uint64_t cover_id);
/* Release a deferred DMA-BUF token (cover_id == 0 && token == 0 releases all). */
void     nsc_release_deferred(uint64_t cover_id, uint64_t token);
bool     nsc_cover_alive(uint64_t cover_id);
size_t   nsc_take_notification(char* buf, size_t cap);
/* Fast lock-free check: whether any plugin currently holds extra rects on any monitor. */
bool     nsc_has_extra_rects(void);
/* Whether another plugin's picture lies over every window of the monitor right now: then
 * only its rects are covered, not the windows (see set_overlay in noshare_cover_api.h). */
bool     nsc_overlaid(int64_t monitor_id);
/* A new picture of the monitor is drawn: overlays have to be said again. */
void     nsc_end_overlays(int64_t monitor_id);
/* The monitor is gone, and so is everything other plugins said about it. */
void     nsc_forget_monitor(int64_t monitor_id);
/* A capture draws the monitor anew for itself (CSceneSwap): what plugins say in between is
 * about that picture, then what they said about the one on the monitor holds again. */
void     nsc_redraw_begins(int64_t monitor_id);
void     nsc_redraw_ends(void);
size_t   nsc_extra_rects(int64_t monitor_id, nsc_extra_rect* out, size_t cap);
/* The answer of `hyprctl clients` or `activewindow` (text, len bytes) with noScreenShare and
 * noScreenShareCover for every window in it that windows has. Returns the length of the
 * result, written to out only if it fits in cap. 0 = failed, keep text. */
size_t   nsc_annotate_clients(const char* text, size_t len, bool json, const nsc_window_info* windows, size_t count, char* out, size_t cap);

/* Public ABI implementation (noshare_cover_api.h). It is exported by the
 * noshare_cover_* wrappers in shim/main.cpp: the whole Rust archive is linked
 * hidden (--exclude-libs) so it doesn't share symbols with other plugins. */
uint32_t nsc_api_api_version(void);
bool     nsc_api_set_gone_callback(uint64_t client, void (*cb)(void* user), void* user);
void     nsc_api_notify_gone(void);
uint64_t nsc_api_register_client(const char* name);
void     nsc_api_unregister_client(uint64_t client);
bool     nsc_api_set_rects(uint64_t client, int monitor_id, const noshare_cover_rect* rects, size_t count);
bool     nsc_api_set_overlay(uint64_t client, int monitor_id, const noshare_cover_rect* rects, size_t count);
bool     nsc_api_set_tiles(uint64_t client, int monitor_id, const noshare_cover_tile* tiles, size_t count);
bool     nsc_api_clear_client_rects(uint64_t client);
void     nsc_api_clear_extra_rects(void);
void     nsc_api_add_extra_rect(int monitor_id, double x, double y, double w, double h, double rounding);

#ifdef __cplusplus
}
#endif

#endif
