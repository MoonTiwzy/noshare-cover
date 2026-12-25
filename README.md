<div align="center">

# noshare-cover

**Private windows don't have to be a black box on stream.**<br>
A Hyprland plugin that shows an image, a GIF or a video in place of every
`no_screen_share` window in a screen capture.

[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-3b9cff)](LICENSE)
![Hyprland 0.57](https://img.shields.io/badge/Hyprland-0.57-58e1ff)
![Rust](https://img.shields.io/badge/core-Rust-e6522c?logo=rust&logoColor=white)
[![hyprpm](https://img.shields.io/badge/install-hyprpm-8a63d2)](#install)
[![Nix flake](https://img.shields.io/badge/Nix-flake-5277c3?logo=nixos&logoColor=white)](#nix)

[Install](#install) · [Config](#config) · [Video decoding](#video-decoding) · [API](#api-for-other-plugins) · [Architecture](ARCHITECTURE.md) · [Русский](README.ru.md)

</div>

<p align="center"><img src="docs/preview.webp" alt="A hidden window stays in one place while the world around it changes: black in the capture, then a video, pixelated, blurred, transparent; on your own screen it is a chat" width="960"><br>
<sub>Photos in the preview, edited: <a href="https://commons.wikimedia.org/wiki/File:J%C3%B8lstravatnet_mars2011.jpg">lake</a> by Cool guy, <a href="https://commons.wikimedia.org/wiki/File:3_colors_Led_bathroom_mirror.jpg">mirror</a> by Josie-kimm, both <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a></sub></p>

## What it does

Hyprland can hide a window from screen sharing, and then viewers see a black rectangle where
it was. With this plugin they see what you chose instead. On your own screen nothing changes.

- **Any cover.** A picture, a GIF or a video (H.264, HEVC, AV1, VP8, VP9), looped and at the
  speed you set, one for everything or one per window.
- **Or no file at all.** `"blur"` and `"pixelate"` show the window's own picture made
  unreadable; `"transparent"` leaves the window out of the capture as if it were not there.
- **Cheap videos.** Decoded on the GPU via Vulkan Video (NVIDIA, AMD, Intel; no CUDA) or VA-API
  (Intel, AMD) with CPU fallback. Heavy or incompatible short videos are optimized automatically
  in the background into a lightweight stream kept in RAM, frames stay in video memory on the
  compositor's GPU (or upload directly as NV12 via GLES 3.00), and the screen repaints only when
  the cover has a new frame.
- **Small and self-contained.** The core is Rust (media, decoding, playback clock, lifecycle,
  public API), with a thin C++ layer for Hyprland's plugin API. Zero link-time FFmpeg or cairo
  dependencies: `libavcodec` and GPU loaders are opened on demand via `dlopen`.
- **Safe to reload.** Repeated `hyprctl plugin unload/load` leaves no threads or memory behind.
- **An API for other plugins**, so an overview or a switcher can show the covers too.

## Quick start

```sh
hyprpm add https://github.com/MoonTiwzy/noshare-cover
hyprpm enable noshare-cover
hyprpm reload
```

```lua
hl.config({ plugin = { no_screen_share_cover = { path_cover = "~/.config/hypr/noshare-cover.gif" } } })
hl.window_rule({ match = { class = "^(org.telegram.desktop)$" }, no_screen_share = true })
```

Everything else (per-window covers, effects, decoder choice) is in [Config](#config).

## Status

> **Status.** Works end to end on a live Hyprland 0.57 (Arch): a window with
> `no_screen_share` shows the cover in a `grim` capture - still image, GIF, H.264, HEVC, AV1,
> VP9 - and survives repeated `hyprctl plugin unload/load` without thread or memory growth
> (`tests/e2e/run.sh`). Builds with Nix against Hyprland 0.57.0 (the hyprwm flake and nixpkgs)
> and with makepkg on Arch. Hyprland 0.56 is no longer supported; on it hyprpm builds the last
> version that is (pinned in `hyprpm.toml`). Hardware decoding covers Vulkan Video (NVIDIA,
> AMD, Intel; zero CUDA) and VA-API (AMD/Intel) with video-memory DMA-BUF frames;
> see [Checking the GPU path](#checking-the-gpu-path).

## Video decoding

| | Codecs | Where it comes from |
|---|---|---|
| Vulkan Video (NVIDIA, AMD, Intel) | H.264, HEVC, VP9, AV1 (8/10-bit) | embedded `gpu-helper`, `libvulkan` via dlopen (no CUDA) |
| VA-API (Intel, AMD) | H.264, HEVC, VP8, VP9, AV1 (8-bit) | embedded `gpu-helper`, `libva` + `libgbm` via dlopen |
| NVDEC (NVIDIA, opt-in `make NSC_NVDEC=1`) | H.264, HEVC, VP8, VP9, AV1 | `libcuda`/`libnvcuvid` from the driver, dlopen |
| CPU | H.264 (incl. High 10, 4:2:2, 4:4:4), HEVC, VP8, VP9, AV1 | system `libavcodec` (FFmpeg), dlopen |

`backend = "auto"` picks the lightest zero-CUDA path for the cover: on AMD/Intel it tries
Vulkan Video then VA-API on the compositor's GPU, then awake secondary GPUs, then CPU
(`libavcodec`); on NVIDIA it keeps small covers on direct CPU NV12 so tiny loops don't spin up
GPU decode clocks and uses Vulkan Video for larger videos. It never loads CUDA/NVDEC or
`nvidia-vaapi-driver` automatically: loading CUDA into the compositor keeps a persistent
context in VRAM, whereas Vulkan Video tears down cleanly when idle. `"gpu"` tries Vulkan Video
and non-NVIDIA VA-API and never falls back to CPU (still no CUDA); `"cpu"` never touches the
GPU. Explicit `"vulkan"` (or `"vk"`), `"vaapi"` (or `"va"`), and `"nvdec"` (or `"cuda"`,
requires building with `make NSC_NVDEC=1`) pin that specific backend. A missing library is not
an error for the plugin: it tells you once which package to install and uses what is there.

With `optimize = true` (the default), heavy or suboptimal short video covers (high bit depth,
non-4:2:0 chroma, deep reference buffers, B-frames, oversized resolution, or frame rates above
`fps`) play immediately as-is while `ffmpeg` transcodes a compact H.264 8-bit 4:2:0 copy in the
background (baking in any `fps` cap) and hot-swaps it seamlessly without a black frame. By
default (`optimize_cache_dir = ""`) optimized streams stay strictly in RAM (`memfd`) with zero
disk writes and are freed when capture stops; setting `optimize_cache_dir` persists them across
restarts, and `optimize = false` disables optimization altogether.

On the compositor's own GPU, Vulkan Video and VA-API keep frames in video memory without CPU
readback: 2-plane NV12 (via `OPAQUE_FD` / `GL_EXT_memory_object_fd` optimal tiling or DMA-BUF)
or RGB DMA-BUF. Vulkan Video handles 8-bit and 10-bit streams across BT.601, BT.709, and
BT.2020 on the GPU, copies 8-bit 4:2:0 NV12 directly on the decode queue (`QF 3`) without
running compute shaders (letting the GLES 3.00 shader handle mild downscales cleanly), uses
compute downscaling only for steeper shrinks and 10-bit streams, and paces frames before
converting them. Under an `fps` cap, skipped frames are dropped before copy, conversion, or
upload. CPU video covers (and cross-GPU or fallback paths) pack frames directly into NV12 with
fast AVX2 downscaling to the drawn size, skip identical consecutive frames, and convert YUV to
RGB on the GPU via a GLES 3.00 shader. On HDR/wide-gamut targets, RGB streams, or drivers
without GLES 3.00, the plugin falls back automatically to CPU BGRA (AVX2 where available). If
Hyprland's driver refuses a video-memory or NV12 frame, the cover switches to the fallback path
by itself.

While a monitor with a video or GIF cover is being shared, the plugin damages the cover area
whenever the cover has a new frame: a 24 fps video has the monitor repaint 24 times a second,
a still picture not at all. Hyprland only produces capture frames when the monitor repaints, so
otherwise the cover would stall on a static monitor.

## Config

```lua
hl.config({
    plugin = {
        no_screen_share_cover = {
            -- png, jpg, jpeg, gif, mp4, m4v, mov, webm, mkv,
            -- or "transparent", "blur", "pixelate" (see below)
            path_cover = "~/.config/hypr/noshare-cover.gif",
            loop = true,
            speed = 1.0,
            -- max cover frame rate (0 = native, 1..240)
            fps = 0,
            -- video decode: "auto", "gpu", "cpu", or explicit "vulkan", "vaapi", "nvdec"
            backend = "auto",
            -- render node for GPU decode; empty = the compositor's GPU, else the first /dev/dri/renderD*
            gpu_device = "",
            -- optimize heavy/suboptimal short video covers in the background via ffmpeg
            optimize = true,
            -- optional folder to persist optimized videos across restarts; empty = RAM only (memfd)
            optimize_cache_dir = "",
            -- ms to keep the cover after a closed window's animation ends
            close_hold = 0,
            -- capture clients (exe names) that see hidden windows as they are
            show_to = "",
            -- if set, hide only from these clients; everyone else sees everything
            hide_from = "",
            -- keep the cursor visible over covers when the capture shows it
            cursor_over_covers = true,
        },
    },
})
```

`path_cover` is the fallback. Without it the plugin uses the first existing file among
`~/.config/hypr/noshare-cover.{gif,jpg,jpeg,png,mp4}`; if there is none, windows without a
cover of their own just get the black box, no error. `~` is expanded.

A window can override the media, speed, loop, fps and hold with a rule. Plugin rule fields are
flat, plain Lua names, so `hl.window_rule` takes them directly, no wrappers:

```lua
hl.window_rule({
    match = { class = [[^(com\.ayugram\.desktop)$]] },
    no_screen_share = true,
    no_screen_share_cover = "~/.config/hypr/NoCover/67.mp4", -- media for this window
    no_screen_share_cover_speed = 1.5,                        -- optional
    no_screen_share_cover_loop = false,                       -- optional
    no_screen_share_cover_fps = 30,                           -- optional, overrides fps (0 = native)
    no_screen_share_cover_hold = 300,                         -- optional, overrides close_hold
})
```

Layer-shell surfaces (bars, launchers, wallpapers) work the same way through layer rules:

```lua
hl.layer_rule({
    match = { namespace = "waybar" },
    no_screen_share = true,
    no_screen_share_cover = "~/.config/hypr/NoCover/bar.png",
})
```

Instead of media, a window or layer can get `"transparent"`: it is left out of the capture as if
it wasn't there, and the stream shows what is behind it (a hidden window behind it keeps its
cover). Meant for notifications, OSDs and other popups that should simply not exist in a stream:

```lua
hl.layer_rule({
    match = { namespace = "notifications" },
    no_screen_share = true,
    no_screen_share_cover = "transparent",
})
```

`path_cover = "transparent"` does this for every hidden surface without a cover of its own.
`show_to` and `hide_from` apply as they do to covers, and the close animation is left out too.
While such a surface is on a captured monitor, every capture frame draws that monitor once more
without it, so it costs one extra render of the monitor per captured frame, and nothing when
there is none.

`"blur"` and `"pixelate"` show the surface's own picture, blurred or pixelated, so the stream
sees that something is there but not what. A number sets the strength in capture pixels: the
size of the blur (`"blur 40"`, default 24) or the block size (`"pixelate 32"`, default 20). Each
block is the average of the pixels under it. Menus and tooltips of such a window get the same
effect. Small text needs a strong enough setting to stay unreadable; a blurred or pixelated
picture still shows shapes and colors.

A software cursor (`cursor:no_hardware_cursors`, which is usual on NVIDIA) is drawn into the
picture of the monitor, so a cover over a window used to hide the cursor too. It is drawn again
over the covers now; `cursor_over_covers = false` turns that off. A hardware cursor that the
capture asked for was always on top.

Hyprland's picture of the monitor has the software cursor also for a capture that didn't ask
for it (a Discord stream, `grim` without `-c`), so over the covers it is drawn in such a capture
too: otherwise the cursor would be everywhere but over them. The transparent scene, which is
drawn for the capture alone, has it as well, so a stream does not lose its cursor while a
transparent surface is shown. Only for a client that sees hidden surfaces as they are (`show_to`:
a screenshot tool, a shell's own captures) the scene leaves the cursor out unless that client
asked for it (`grim -c`). The scene uses Hyprland's borrowed work buffers, which Hyprland
reclaims automatically after ~5 s of idle.

The field names of the original plugin (`["no_screen_share_cover:path_cover"]`,
`[":speed"]`, `[":loop"]`, `[":fps"]`) still work.

Without `no_screen_share` the window is not covered. If several rules match, the last value wins.

A window placed on top of a hidden one stays visible in the stream: the cover (or the black box)
is drawn only where the hidden window actually shows. Under a translucent window on top the
cover is drawn too and the window is drawn again over it, with its own opacity and blur, so what
shows through it is the cover, never the hidden window. The border of a window on top, opaque
or not, lies outside the window and is drawn again over the cover as well. Layers above
windows (bars, launchers, notifications) are drawn again over the cover the same way.

With `decoration:wobble` Hyprland bends a window while it moves. Its cover bends with it, the
same way (the cover takes the window's own transformers), so the window never shows from
behind a cover that stands still; a window that wobbles above a hidden one is drawn again over
the cover, bent as it is (its border is not). `blur` and `pixelate` are made of the picture,
which has the window bent already: they go over the area the bent window is in.
`decoration:motion_blur` is not followed: the trail of a hidden window stays outside its cover.

When a window or layer closes, Hyprland replaces it with a snapshot for the close animation,
and `no_screen_share` does not apply to that snapshot, so without the plugin its content
flashes in the stream. The cover follows the snapshot until the animation ends, then stays for
`close_hold` ms (per window or layer rule: `no_screen_share_cover_hold`). `0` covers just the
animation.

The same hold applies when a window stops being hidden while it stays on screen, e.g. a rule
that matches the title stops matching. A browser changes the window title before it repaints,
so when you switch away from a matching tab the old page would otherwise reach the stream for
a frame or two; set `no_screen_share_cover_hold` (e.g. 300) on such a rule. Clients listed in
`show_to` get neither this hold nor the cover over a closing window: they see it as it is.

`hyprctl clients` and `hyprctl activewindow` (plain and `-j`) show what the plugin does to
each window:

```
	noScreenShare: 1
	noScreenShareCover: /home/me/.config/hypr/NoCover/67.mp4
```

`noScreenShare` tells whether the window is hidden from captures, `noScreenShareCover` what
covers it: the file that plays, or `transparent`, `blur 24`, `pixelate 20`. Empty on a hidden
window means it gets the black box (no cover is set and there is no default file).

By default hidden windows are covered in every capture: portal streams (browsers, Discord,
OBS via PipeWire) and clients that capture the screen directly (grim, wf-recorder,
gpu-screen-recorder, OBS with wlrobs). The capture client is told apart by its executable
(`/proc/<pid>/exe` of the Wayland client). `show_to = "grim, hyprshot"` lets those clients see
hidden windows as they are, for example for your own screenshots. `hide_from =
"xdg-desktop-portal-hyprland"` does the opposite: windows are hidden only from the listed
clients (here, only from portal streams) and a client that can't be identified is still
covered. Names are separated by commas or spaces. With both lists empty the plugin never
looks the client up.

A name matches any executable with that name; an entry with a slash (`/usr/bin/grim`) is a full
path and matches only that file. `~/` is expanded and symlinks are resolved, so
`/run/current-system/sw/bin/grim` or `~/.nix-profile/bin/grim` match the store path the client
runs from (checked again every second, so a NixOS switch or an update is picked up). Paths
with spaces or commas can't be listed. When `/proc/<pid>/exe` can't be read (`hidepid`, another
user), the plugin falls back to the process name from `/proc/<pid>/comm`. A process sets that
name itself, so such a client never gets through `show_to` (a notification says so once per
name); it is only matched against `hide_from`.

`show_to` is a convenience, not a security boundary. Any program running as your user can
copy grim under a listed name, or run the real one with its own code (`LD_PRELOAD`), and then
it sees what grim sees. The plugin keeps hidden windows out of streams and recordings, not
away from software on your machine.

The same lists work per window or layer rule, and then only the rule's own lists apply to
that surface:

```lua
hl.window_rule({ match = { class = "org.telegram.desktop" }, no_screen_share = true,
    no_screen_share_show_to = "grim" })               -- screenshots see it, streams don't
hl.layer_rule({ match = { namespace = "waybar" }, no_screen_share = true,
    no_screen_share_hide_from = "xdg-desktop-portal-hyprland" })
```

A hidden background layer (e.g. the wallpaper) is covered over its whole area, including the
windows on top of it, the same as Hyprland's own black box.

Cursor zoom (`cursor:zoom_factor`) is handled too: the stream gets the zoomed image, while
Hyprland places its own `no_screen_share` boxes as if there were no zoom, so they miss the
windows. While the monitor is zoomed the plugin draws all the boxes itself where the windows
actually are: covers, or plain black for windows (and their popups) without a cover.

Errors (missing file, unknown format, broken video, bad `backend`) are shown once as a
Hyprland notification, not every frame. A missing file is picked up automatically once it
appears and has finished being written.

With hyprpm you may see `unknown config key 'plugin.no_screen_share_cover...'` at startup:
the config is read before hyprpm loads the plugin. Hyprland reloads the config after the
plugin is loaded and the error goes away.

## API for other plugins

Overlays that draw previews of windows (e.g. gloview) can ask noshare-cover to cover their
boxes too - with black or with the same cover as the window. Header-only, nothing to link:
[`include/noshare_cover_api.h`](include/noshare_cover_api.h).

```c
#include "noshare_cover_api.h"

static noshare_cover_api nsc;
static uint64_t          client;

// PLUGIN_INIT (or later, once noshare-cover is there). By its handle: after an update the
// previous copy may still be in memory, and noshare_cover_bind, which searches, can find it
for (auto* p : g_pPluginSystem->getAllPlugins()) {
    if (noshare_cover_bind_handle(&nsc, p->m_handle) != 0 || !nsc.set_gone_callback)
        continue;
    client = nsc.register_client("my-overlay");
    nsc.set_gone_callback(client, on_gone, NULL); // forget nsc and client there
}

// each overlay frame, per monitor - atomically replaces this client's rects there
noshare_cover_rect r = {x, y, w, h, rounding, window_address, NOSHARE_COVER_FILL_WINDOW};
nsc.set_rects(client, monitor_id, &r, 1);

// the same for an overlay that fills the monitor and lies over every window (an overview):
// the windows below get no covers of their own, which would lie on top of the overlay. It
// counts for the picture being drawn: say it each time you add yours at RENDER_POST_WINDOWS
if (nsc.set_overlay)
    nsc.set_overlay(client, monitor_id, &r, 1);

// and if other windows lie over the hidden ones on your picture: nsc.set_tiles, with all of
// them bottom to top (see noshare_cover_tile). The covers then go under those windows

// overlay closed:   nsc.set_rects(client, monitor_id, NULL, 0);
// PLUGIN_EXIT:      nsc.unregister_client(client); noshare_cover_unbind(&nsc);
```

Coordinates are global layout pixels (same space as window position/size). Each client owns
its rects; one plugin can't wipe another's. `on_gone` is called from noshare-cover's
`PLUGIN_EXIT` after its `renderMonitor` hook is removed: forget every pointer into it. The v1
functions `noshare_cover_clear_extra_rects` / `noshare_cover_add_extra_rect` still work
unchanged.

If `renderMonitor` is already hooked by another plugin (gloview does that while noshare-cover
isn't loaded), noshare-cover doesn't refuse to load; it waits until the hook is released.
gloview releases it as soon as it sees noshare-cover, so load order doesn't matter.

## Dependencies

**To build**

| What | Why | Arch | Nix |
|---|---|---|---|
| `cargo` / `rustc` (1.89+) | the Rust core | `rust` | in the flake |
| C++ compiler (C++26), `make`, `pkg-config` | the Hyprland shim | `base-devel`, `pkgconf` | in the flake |
| Hyprland headers | the plugin API | `hyprland` (hyprpm installs its own) | from the Hyprland package |

No `nasm`, `libva`, `gbm`, or FFmpeg headers are needed to build: every decoder and GPU loader
is resolved via `dlopen` at runtime, keeping the build small and fast (`Makefile` automatically
uses `lld` when installed). `make NSC_VAAPI=0` or `make NSC_VULKAN=0` omits that GPU backend
from the embedded helper (setting both to `0` skips `gpu-helper` entirely); `make NSC_NVDEC=1`
opts into the legacy CUDA/NVDEC backend (off by default since Vulkan Video covers NVIDIA
without CUDA). `make` checks build tools first and lists anything missing.

**At runtime** (all optional, the plugin loads without any of them)

| What | For | Arch |
|---|---|---|
| `vulkan-icd-loader` + Vulkan driver | GPU decoding via Vulkan Video (NVIDIA, AMD, Intel) | `vulkan-icd-loader` + driver |
| `libva` + `libgbm` + a VA-API driver | GPU decoding via VA-API (Intel, AMD) | `libva`, `mesa` / `intel-media-driver` |
| `ffmpeg` (`libavcodec` + `ffmpeg` CLI) | CPU decoding for all codecs (H.264/HEVC/AV1/VP8/VP9) and automatic video optimization | `ffmpeg` |
| NVIDIA driver (`libcuda`, `libnvcuvid`) | legacy `backend = "nvdec"` when built with `NSC_NVDEC=1` | `nvidia-utils` |

Images and GIFs need nothing extra. With Nix, `ffmpeg-headless` (`libavcodec` and `ffmpeg`
CLI), `vulkan-loader`, `libva`, and `libgbm` are referenced directly from the store; GPU
drivers (Vulkan ICDs, VA-API drivers, NVIDIA driver) come from the system
(`/run/opengl-driver`).

## Install

### hyprpm (Arch and others)

Needs only `cargo`, `pkg-config`, and a C++26 compiler to build (Arch:
`pacman -S rust pkgconf`). If something is missing, `make` says what and which package to
install.

```sh
hyprpm add https://github.com/MoonTiwzy/noshare-cover
hyprpm enable noshare-cover
hyprpm reload
```

No trailing `/` in the URL: with it hyprpm can't derive the repository name and installs the
plugin outside its own directory. hyprpm builds against the running Hyprland and loads the
plugin itself. Do not also call `hl.plugin.load`.

hyprpm keeps cargo's build directory in `~/.cache/noshare-cover/target`, so a rebuild after a
Hyprland update compiles only changed crates and the C++ shim. Delete the directory at any time
to free space; the next build starts fresh.

### Arch

`packaging/arch/PKGBUILD` (`makepkg -si`). Rebuild it after every `hyprland` update: a plugin
built for other headers refuses to load instead of crashing the compositor.

```lua
hl.plugin.load("/usr/lib/hyprland/plugins/libnoshare-cover.so")
```

### Nix

The plugin must be built against the exact Hyprland you run, otherwise it refuses to load with
`built for Hyprland <commit>, running <commit>`. The easiest way is the Home Manager module: it
builds against the system `programs.hyprland.package` when the NixOS module is enabled (that is
the Hyprland started through `/run/wrappers`), otherwise against
`wayland.windowManager.hyprland.package`:

```nix
inputs.noshare-cover = {
  url = "github:MoonTiwzy/noshare-cover";
  inputs.nixpkgs.follows = "nixpkgs";
};
```

```nix
imports = [ inputs.noshare-cover.homeManagerModules.default ];
programs.noshare-cover.enable = true;
# adds it to wayland.windowManager.hyprland.plugins; to load it yourself use
# "${config.programs.noshare-cover.package}/lib/libnoshare-cover.so"
```

Without Home Manager, on NixOS:
`inputs.noshare-cover.lib.mkNoshareCover pkgs config.programs.hyprland.package`.

The prebuilt packages only fit specific setups. `packages.default` is built against the flake's
`hyprland` input, so it is right only if you run Hyprland from that same input (add
`inputs.hyprland.follows = "hyprland"` and set `programs.hyprland.package` to it).
`packages.nixpkgs` is built against `hyprland` from the nixpkgs this flake is locked to. There is
also `overlays.default` (`pkgs.hyprlandPlugins.noshare-cover`, built against `final.hyprland`).

To see which Hyprland is running: `hyprctl version`.

## Checking the GPU path

```sh
NOSHARE_COVER_DEBUG=/tmp/nsc.log Hyprland   # or export it in the session
```

Set `backend = "gpu"` (or explicit `"vulkan"`, `"vaapi"`, `"nvdec"`) and a video `path_cover`,
start any screen capture, then read `/tmp/nsc.log` and the Hyprland notification: with GPU-only
modes the plugin never falls back to CPU, so a GPU problem is reported instead of hidden.
Useful: `vulkaninfo --summary` (Vulkan Video extensions), `vainfo` (VA-API driver), `nvidia-smi`.
A line `from video memory, buffer N imported: ok` in the log means frames are shown without
being copied to system memory.

`gpu_device` can point at another GPU than the one that runs the session, e.g. decode the
covers on an AMD or Intel iGPU and keep the NVIDIA card free (the frames then go through
system memory). `LIBVA_DRIVER_NAME`, which NVIDIA
setups often set to `nvidia`, applies to every device in libva; when it names another GPU's
driver, the plugin loads the render node's own one (radeonsi for AMD, iHD/i965 for Intel).

## Development

```sh
cargo test --workspace          # core + gpu-helper + CPU codec/FFI suite (no GPU touched)
NSC_TEST_MEDIA=dir cargo test   # + real files: h264.mp4, av1.mp4, vp9.webm (decoded and checked)
NSC_TEST_MEDIA=dir NSC_TEST_GPU=/dev/dri/renderD129 NSC_GPU_HELPER=target/release/libnoshare_cover_gpu.so \
    cargo test --release        # + the same files on that GPU (cargo build --release -p noshare-cover-gpu first)
tests/e2e/run.sh ./libnoshare-cover.so <media dir>   # live Hyprland + grim, unload/load cycles
tests/e2e/with-gloview.sh ./libnoshare-cover.so ./gloview.so   # together with gloview
tests/e2e/hyprctl.sh ./libnoshare-cover.so       # the plugin's fields in hyprctl clients / activewindow
tests/e2e/wobble.sh ./libnoshare-cover.so        # covers bend with decoration:wobble, nothing shows from behind
tests/e2e/pump.sh ./libnoshare-cover.so          # a stream gets frames at the cover's own frame rate
tests/e2e/video-memory.sh ./libnoshare-cover.so  # GPU frames shown from video memory look like the CPU's
cargo clippy -p noshare-cover -p noshare-cover-gpu -p vk-core -p vk-sys --all-features --all-targets --no-deps -- -D warnings
make                       # libnoshare-cover.so (Hyprland headers via pkg-config; NSC_VAAPI=0 / NSC_VULKAN=0 / NSC_NVDEC=1)
nix build                  # hermetic build + tests
```
