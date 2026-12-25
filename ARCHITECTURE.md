# noshare-cover 2.4 architecture

## Why not "pure Rust"

A Hyprland plugin is a `.so` tied to the C++ ABI of one Hyprland build. Drawing into a
screencopy frame needs a hook on the private method `Screenshare::CScreenshareFrame::renderMonitor`
plus render pass classes (`CTexPassElement`, `CRectPassElement`, custom GLES 3.00 NV12 pass),
window/layer rules (`Desktop::Rule`) and config values (`Config::Values`). Hyprland has no C API
for any of that, and its C++ ABI can't be called from Rust reliably (`SP<>` templates, virtual
classes, header versions). So: **all logic lives in Rust, with a thin C++ layer only where the C++
ABI is unavoidable.** The layer (`shim/`, a file per job, see `shim/shim.hpp`) has no media
logic.

```
                    ┌──────────────── Hyprland (C++) ───────────────────┐
  CScreenshareFrame │ renderMonitor ──hook──▶ shim/capture.cpp          │
                    │                         │ config, window/layer     │
                    │                         │ rules, geometry,         │
                    │                         │ paint + paint_media +    │
                    │                         │ paint_border +           │
                    │                         │ paint_nv12 + GLsync      │
                    └─────────────────────────┼──────────────────────────┘
                                              │ C ABI (include/noshare_cover.h)
                    ┌─────────────────────────▼──────── Rust (src/) ─────┐
                    │ ffi.rs      entry points, panic guards              │
                    │ registry.rs covers: cache, rule cache, epoch, gc    │
                    │ config.rs   settings, rule overrides, backend, GPU  │
                    │ dl.rs       PinnedLibrary / OwnedLibrary (dlopen)   │
                    │ media/      still (png_dec/jpg) · gif · video       │
                    │   video/    demux → decode → NV12/BGRA · worker     │
                    │ gpu.rs      render node selection & runtime_status  │
                    │ frame.rs    frame: NV12/BGRA, dmabuf, opaque_fd     │
                    │ extra.rs    public API for other plugins            │
                    └────────────────────────────────────────────────────┘
```

Hardware decoding (Vulkan Video + VA-API) lives in a separate small library, `gpu-helper`
(`noshare-cover-gpu`, C ABI v7), built from a zero-dep `gpu-helper/vk-sys` crate, `gpu-helper/vk-core`,
zero-dep `vendor/cros-codecs` parsers, split `vendor/cros-codecs-vaapi`, and pruned `vendor/cros-libva`.
Its uncompressed bytes are embedded into the plugin's `.rodata` at build time (via `.incbin` or
`include_bytes!`, kept uncompressed so Nix's runtime closure scanner retains `/nix/store/...`
paths) and loaded lazily from a `memfd` via `OwnedLibrary` on the first GPU video, then unloaded
automatically when the last GPU decoder closes. Every system dependency (`libvulkan.so.1`,
`libva.so.2`, `libva-drm.so.2`, `libgbm.so.1`) is loaded at runtime via `dlopen`
(`RTLD_NODELETE`), so `gpu-helper` has zero non-libc `DT_NEEDED` dependencies and the plugin
requires no `nasm`, `libva`, `gbm`, or FFmpeg headers at build time. The C++ paint path is split
into `paint.cpp`, `paint_media.cpp`, `paint_border.cpp` (isolating `std::format`), and
`paint_nv12.cpp`; `Cargo.toml` uses `lto = "off"` with per-crate optimization levels and
`Makefile` compiles C++ with `-Os -pipe`, links with `-Wl,-s`, auto-detects `ld.lld`, and keeps
legacy CUDA `nvdec` opt-in (`NSC_NVDEC=1`).

## A screencopy frame

1. Hyprland renders a screencopy frame → our hook → the original → `paintCovers`.
2. The layer hands the current config to the core (`nsc_set_settings`, also on every config
   reload) when a value changed, and once a second when `path_cover` is empty (the default
   file may appear). If it changed, the core closes all sources and bumps the epoch; the
   layer then drops its textures. Covers are opened lazily on the first capture frame (never
   at compositor boot/idle); on the first frame of a capture (`nsc_set_wait_first`), the
   core may wait up to 120 ms for a cold cover so single-shot screenshots don't get a black
   box.
3. For every window and layer with `no_screen_share`: geometry as Hyprland computes it,
   rule overrides → `nsc_resolve` → frame. A surface's rules are collected once per frame
   (`CRuleCache`), however often the frame asks for them, and `registry.rs` caches resolved
   `(rule_path, rule_speed, rule_loop, rule_fps) -> PlayParams` so steady-state frame lookups do zero
   heap allocations and zero `getenv("HOME")` calls. Covers with the same (file, speed, loop, fps)
   share one source and one texture; a source is polled once per frame however many windows
   show it. Every request says how large the cover is drawn; the source gets the largest size
   asked for lately and may hand out smaller frames (see Video).
4. Frame → texture:
   - **CPU NV12 (`DRM_FORMAT_NV12`, 2 planes)**, **GPU 2-plane NV12 `OPAQUE_FD`
     (`NSC_FRAME_OPAQUE_FD`, `GL_EXT_memory_object_fd` optimal tiling `GL_R8` + `GL_RG8`)**,
     and **GPU 2-plane NV12 DMA-BUF (`DRM_FORMAT_R8` + `DRM_FORMAT_GR88`)**: handled by
     `shim/paint_nv12.cpp` (`CNv12PassElement`, `#version 300 es` shader with cached YUV
     uniforms and `u_filterOff`: 1-tap `GL_LINEAR` when `<= 2x` shrink, 4-tap box filter on Y
     when `> 2x`). CPU NV12 uses an adaptive 1-slot `GL_R8`/`GL_RG8` texture pair gated by a
     non-blocking `GLsync` (lazily allocating slot 1 only when the GPU is still reading slot 0,
     reclaiming slot 1 after 5 s). GPU NV12 imports each `buffer_id` into a 6-slot LRU
     (matching `MAX_OUT = 5`, zero mid-stream churn) via `glImportMemoryFdEXT` (using
     `F_DUPFD_CLOEXEC` + `GL_DEDICATED_MEMORY_OBJECT_EXT` for `OPAQUE_FD`) or `EGLImageKHR`
     (for DMA-BUF), gating buffer-token return on `GLsync` (deduped by `(cover_id, Arc::ptr_eq)`
     and polled early in `pumpTick` whenever `hasPendingTokens()` is true). Shared R8+GR88
     modifiers (`nsc_set_nv12_modifiers`) and GL driver/device UUIDs (`nsc_set_gl_uuids`) are
     queried once and matched against Vulkan's `VkPhysicalDeviceIDProperties`. Transient CPU
     fallback frames preserve the cover's GPU NV12 cache; on HDR/wide-gamut targets or GL errors,
     the shim calls `nsc_refuse_cpu_nv12` / `nsc_refuse_video_memory` and falls back to BGRA.
   - **BGRA / RGB**: CPU pixels (`DRM_FORMAT_ARGB8888` or opaque `DRM_FORMAT_XRGB8888`) via
     `createTexture` / `ITexture::update` (adaptive 1-slot + `GLsync` for animated updates),
     single-plane RGB dmabuf via `createTexture(SDMABUFAttrs)` cached in a 6-slot LRU per
     cover. Evicted decoder buffer IDs are drained each frame via `nsc_take_evicted_buffers` so
     stale GPU textures are freed immediately. Blur effects cap workbuffers to 2 ping-pong
     targets using sub-rect viewports.
5. Rectangles from other plugins (gloview's overview tiles) get black or the window's cover.
   While a client says that its picture lies over every window of the monitor (`set_overlay`),
   step 3 paints nothing for windows: only the rectangles and the hidden layers are covered.
   That is said for one picture: `RENDER_BEGIN` of the next drawn frame ends it. A capture that
   redraws the scene (transparent covers) puts what was said by (`nsc_redraw_begins`), hears
   the clients anew while it draws, and takes the monitor's back when it is done.
   With `set_tiles` the client also lists the windows over the hidden ones, bottom to top. As on
   the desktop (step 3), opaque ones are cut out of the covers below them and translucent ones
   are drawn again over them, from their surfaces, at the size they have on the tile.
6. `nsc_end_frame`: covers untouched for >2 s during active capture trigger soft-idle (`idle(true)`)
   to release GPU/scratch buffers promptly; covers nobody showed for 5 s (including the default
   cover) are closed (for video that stops the thread); one on a captured monitor that doesn't
   repaint counts as shown while the pump asks about it (see 7). Once capture stops, `nsc_gc(true)`
   evicts all remaining covers off the render thread and follow-up `nsc_gc(false)` calls reap the
   finished background workers so idle memory and GPU usage drop to zero. A video or GIF source is
   never closed on the render thread: retiring loaders and closing video sources run on a
   background reaper thread (joined on unload).
7. While a monitor is being shared and shows a media cover, a microsecond `CEventLoopTimer`
   (the pump) asks the core when each cover on it has its next frame (`nsc_next_frame_us`),
   polls pending `GLsync` tokens early when `hasPendingTokens()` is true, damages the cover's
   box when the frame is there and sleeps until the next one is due (`syncPumpAfterFrame`
   evaluates `minUs` and prunes `< 0` covers before arming, using a 500 us follow-up when a
   frame is already ready right after render): the monitor repaints at the cover's frame rate
   (or its `fps` cap), and not at all for a still or failed cover. Hyprland only produces
   capture frames when the monitor repaints, so a video cover would otherwise stall on a static
   monitor. The question also keeps a video decoding between two frames, and has the core look
   at the file of a shown cover once a second: a file replaced on disk or a missing one that
   appeared (once it stops changing), or a broken one that was fixed, is opened again, and
   the box is damaged when the new picture is there. A new source gets a new cover id, so
   the layer never shows the old texture for it.
8. A capture into a client's dmabuf has no texture to read back, which blur under a
   translucent window over a cover needs: such a frame is drawn into a framebuffer of ours and
   copied over. Only such a frame: one without a hidden window and a translucent one on the
   monitor goes straight into the client's buffer.

## Video

One thread per source. Only the latest decoded frame is exposed (no queue, no memory
growth). The thread sleeps when nobody asks for frames for 1200 ms, also while it waits
for a frame that is a long way off (such a frame in video memory is let go of, so the
decoder gets its buffer back, unless the video doesn't loop and it may be the last one);
after waking up the clock restarts from the current frame instead of catching up. A
source opened ahead of its first capture stops at its first frame until the cover is
shown, so the video starts from its beginning there. Frames more than 80 ms late are
dropped. The first poll of a new source waits up to 120 ms for its first frame. Dropping a
source = `quit` + `notify` + `join`: unloading the plugin leaves no threads. The registry
drops it on a thread of its own, never on the render thread (step 6 above).
A decoder panic is caught in the thread. It and any other decoder error, also one after
frames were shown, are reported, and the cover is the black box until its file changes.
Not when the file changed since it was opened (written over in place, or still being
copied in when it was opened, which goes for any cover): the picture stays if it is in
pixels, and the file is opened again once it stops changing.
A loop starts over where the video's frames end: by the durations the container gives
them, if it does (a Matroska file's duration can be its longer audio's), and never at a
duration the file no longer reaches (a file cut short) or that may be another track's
(where the frames alone say where they end). A Matroska video of a single frame with a
longer track (a picture with a song under it) is read again only once per the file's
duration, as nothing changes on screen in between.

Backend (`backend` in the config):
- `auto`: locality-first, zero-CUDA priority. On an NVIDIA compositor GPU when `cpu_nv12` is
  available, small covers (`<= 1280x720` or single-frame loops) prefer CPU NV12 first (with
  Vulkan Video as spare) to avoid waking GPU decode clocks and VRAM for tiny clips, while
  higher-resolution covers (`> 1280x720`) prefer Vulkan Video first. On AMD/Intel GPUs, `auto`
  tries Vulkan Video then VA-API on the compositor GPU, then awake secondary GPUs
  (`power/runtime_status != suspended`), then the single unified CPU decoder (`libavcodec` via
  `ffmpeg.rs`, supporting H.264 High/High10/4:2:2/4:4:4/GBRP with `libopenh264` fallback,
  HEVC 8/10-bit, VP8/VP9 incl. superframes, and AV1 via `libdav1d` with `max_frame_delay=1`).
  `auto` never loads `libcuda`/`libnvcuvid` or `nvidia-vaapi-driver`.
- `gpu`: Vulkan Video and non-NVIDIA VA-API across GPUs; never falls back to CPU and never loads
  CUDA.
- `cpu`: software `libavcodec` only (codec + resolution tuned thread counts, zero-RAM
  `Weak<[u8]>` duplicate-frame skip, and 1-frame looped freeze).
- `vulkan` (`vk`), `vaapi` (`va`), `nvdec` (`cuda`, opt-in build via `make NSC_NVDEC=1`):
  explicit opt-in backends.
All CPU and driver libraries are loaded via `src/dl.rs::PinnedLibrary` (`RTLD_NODELETE`, using
non-generic `sym_ptr`); `libavcodec` resolves `libavutil` symbols directly from its own
`DT_NEEDED` graph so mismatched major versions can never mix. On NixOS, `flake.nix` injects
verified store paths through `option_env!("NSC_LIB_*")` and `option_env!("NSC_FFMPEG_BIN")`.
If an earlier decoder rejects a stream before producing its first frame (e.g. unsupported
profile), `Pipeline` drops it cleanly and cascades to the next spare, preserving all failure
reasons if every candidate fails. Failed covers report `next_frame_in = -1` (unless an
in-flight `OptimizeJob` is still transcoding them) so the pump never spins.

Background video optimization (`optimize = true`, `optimize_cache_dir = ""`, stored in the
56 B `nsc_settings` ABI at offset 11 and 48):
- `src/media/video/optimize.rs` runs a `< 1 ms` container/SPS header probe (`demux::probe`,
  `parse_h264_sps_summary`) checking codec, bit depth, chroma subsampling, `refs > 1`, B-frames,
  resolution vs orientation-aware bucket, `fps` cap, duration, file size, 1-frame skip, and VP9
  alpha skip.
- Eligible covers play immediately as-is while `OptimizePool` (max 2 concurrent `noshare-opt`
  `pthread` workers, deduplicated by `OptKey = (path, stamp, bucket, effective_fps)`) invokes
  `ffmpeg` (`NOSHARE_COVER_FFMPEG` -> `option_env!("NSC_FFMPEG_BIN")` -> `PATH`) with
  `libx264 -preset veryfast -crf 22 -pix_fmt yuv420p -bf 0 -refs 1 -threads 4 -movflags +write_colr`
  (baking in `fps` when `effective_fps < avg_fps * 0.85`).
- In RAM mode (`optimize_cache_dir == ""`), `ffmpeg` writes directly into a seekable `memfd`
  (`/proc/self/fd/<fd>`, relocated `>= 3` with `FD_CLOEXEC` cleared in `pre_exec`), sealed with
  `F_SEAL_WRITE|SHRINK|GROW|SEAL`, kept in a 64 MiB / 6-entry RAM LRU (24 MiB single-file cap,
  cleared on `gc(true)` / settings change / shutdown); each cover opens an independent seek
  cursor via `File::open("/proc/self/fd/N")` -> `VideoSource::open_file`.
- In disk mode (`optimize_cache_dir != ""`), atomic `.nsc-tmp.<pid>.<seq>.mp4 -> rename` writes
  into a 256 MiB / 64-entry LRU (48 MiB cap), falling back silently to RAM `memfd` on disk error.
- Child processes set `PR_SET_PDEATHSIG(SIGKILL)` + `nice +10`, `Stdio::null()`, PID-reuse-safe
  `SIGKILL` + `try_wait` reaping, and a hard timeout. `Registry` pre-loads the optimized file
  asynchronously and commits the atomic hot-swap only once `first_frame.is_some()` (zero black
  frames, monotone upgrade-only with 750 ms upward-crossing debounce, updating
  `g_closingCoverIds` via `updateClosingCoverId`).

Frame-rate cap (`fps` / `no_screen_share_cover_fps`, `0..=240`, `0` = native): stored in
`nsc_settings.max_fps` (offset 12 in the 56 B struct) and `nsc_play_request.rule_fps`,
enforced by a shared wall-time phase-locked `FpsGate` in `src/clock.rs`:
- Vulkan Video drops capped (and `DROP_LATE`) frames pre-copy/compute via `nsc_vk_drop_ready`.
- CPU decoders keep reference frames decoding intact while skipping `Converter::convert()`.
- GIFs composite skipped delta rects onto `canvas` while skipping scaling, `Arc` copy, and upload.

A frame reaches the layer one of three ways:

1. **Vulkan Video in video memory** (compositor's GPU, NVIDIA/AMD/Intel): pure-Rust Vulkan 1.4
   video decode inside `gpu-helper` (`vk-sys` + `vk-core` via `dlopen`). Uses tight H.264 DPB
   sizing with transparent session-grow fallback, defer-tail `Ok` + non-eager `flush()`, a
   dedicated `COMPUTE | TRANSFER` queue on NVIDIA (avoiding 3D GRCTX VRAM), raw `pthread`
   context init (no TLS pinning across `dlclose`), independent-axis 64 px output bucketing with
   pow2 snap, duplicate `show_existing_frame` skipping (VP9/AV1), and **pace-before-convert**
   (`PACE_LEAD = 3 ms`, `PACE_SLACK = 300 us`, `sync.cv` cold-open frame 0): `nsc_vk_decode`
   decodes into the DPB ready queue, the worker sleeps until `due - 3 ms`, drops any stale
   unconsumed non-CPU `st.latest`, then `nsc_vk_convert_next` writes into an `OutputRing`
   (`RING_TARGET = 2`, `MAX_OUT = 5`, `FREE_KEEP = 2` with 16-release hysteresis so steady-state
   VRAM stays at 2 slots with zero 60 fps thrash or `BgraStaging` spills, and `commit_dmabuf()`
   drops any staging buffer immediately). For zero-copy NV12 export it prefers 2-plane DMA-BUF
   (`R8`+`GR88` modifiers), then **`OPAQUE_FD` 2-plane `VK_IMAGE_TILING_OPTIMAL` NV12** (when
   Vulkan `VkPhysicalDeviceIDProperties` matches the compositor's GL UUIDs, bypassing
   linear/scratch intermediates on NVIDIA), then lazy Tier-2 scratch / tiled RGBA8 DMA-BUF.
   Whenever `decode_queue` (`QF 3`) supports `VK_QUEUE_TRANSFER_BIT` and the stream is 8-bit
   4:2:0 with `src_px <= 1.5 * dst_px`, Y+UV `vkCmdCopyImage` runs **directly on `decode_queue`**
   into `SAMPLED_BIT | TRANSFER_DST_BIT` (no `STORAGE_BIT`) `OPAQUE_FD` NV12 images (0% SM, zero
   QFOT, zero SPIR-V shader compile or compute pool allocation); `QF 2` compute downscale (with
   binary `VkSemaphore` handoff) runs only for `> 1.5x` shrinks and 10-bit streams (compact
   8-bit NV12 output). On idle or unload, `VkDevice` + `VkInstance` tear down completely.
2. **VA-API in video memory** (compositor's non-NVIDIA GPU): `gpu-helper` (`cros-codecs-vaapi`)
   converts decoded NV12 surfaces via VPP into a 4-slot RGB DMA-BUF ring (trimmed on idle;
   BT.2020 falls back to pixels so colours stay accurate). `libva`, `libva-drm`, and `libgbm`
   are all `dlopen`-ed.
3. **CPU pixels (NV12 primary, BGRA fallback)**: `yuv::Converter` downscales oversized frames
   with independent-axis 64 px bucketing + pow2 snap using an AVX2 `vpshufb` (`HBlock16`)
   horizontal resampler and fused 1-pass AVX2 `blend_interleave_uv_row` across 4:2:0, 4:2:2,
   4:4:4, 4:4:0, Mono, and 8/10/12/16-bit inputs (streaming 2-row 10-bit reduction and AVX2
   10-bit 4:4:4 packing with zero `deep` scratch). When `cpu_nv12` is active (GLES 3.00
   compositor, non-Identity matrix), AVX2/scalar routines pack Y and interleaved UV directly
   into `CpuFormat::Nv12` (1.5 bytes/px, no CPU matrix math) for `shim/paint_nv12.cpp`.
   Otherwise it converts to premultiplied BGRA (`DRM_FORMAT_XRGB8888` for opaque video/stills)
   using AVX2/scalar integer math. Fresh allocations use `alloc_arc_filled` (avoiding redundant
   zero-fill) and output buffers are pooled and released on idle.

## Coexisting with other plugins

Hyprland's function hooks are exclusive: two plugins can't hook `renderMonitor` at once.
gloview hooks it itself while noshare-cover isn't loaded. If the hook is taken when
noshare-cover loads, noshare-cover keeps retrying instead of refusing to load; gloview
re-checks after every config reload (Hyprland reloads after each plugin load/unload),
lets go of the hook and switches to noshare-cover's API. On unload noshare-cover removes
its hook first and then calls API clients' gone callbacks, so gloview can take the hook
back and never has to keep a dlopen handle that would pin noshare-cover in memory.

## Lifecycle and safety

- No panic reaches Hyprland: every `extern "C"` entry is wrapped in `catch_unwind`.
- `PLUGIN_EXIT`: stop timers, remove the hook first (Hyprland removes hooks only *after*
  EXIT), notify API clients, drop textures, `nsc_shutdown` (joins all threads), then rule
  effects and config values.
- The Rust archive is linked hidden (`--exclude-libs,ALL`); the public API is exported by
  thin wrappers in `shim/main.cpp`. Do not use a version script with `local: *`: it also
  localizes Hyprland's inline globals (`g_pHyprRenderer` & co) and the plugin ends up with
  its own null copies.
- `-fno-gnu-unique`: without it glibc marks the `.so` NODELETE and a reload silently gets
  the old image.
- On load the plugin compares `__hyprland_api_get_hash()` with the headers it was built
  against and refuses to load on mismatch instead of crashing the compositor.
- C ABI struct layouts are pinned by numbers on both sides (`static_assert` in the header,
  the `ffi::tests::abi_layout` test).

## Status

| Part | State |
|---|---|
| Config, window and layer rules (flat Lua fields), `fps` cap, `optimize` / `optimize_cache_dir`, `backend` (`auto`/`gpu`/`cpu`/`vulkan`/`vaapi`/`nvdec`), `gpu_device` | ✅ tests + live Hyprland |
| PNG (`png_dec` over `fdeflate`) / JPEG / GIF (with `FpsGate`) | ✅ tests + live Hyprland |
| MP4/MOV (pruned zero-dep `re_mp4`), WebM/MKV demuxers (`open_file` + `< 1 ms` `probe`) | ✅ tests on real files |
| CPU: unified `libavcodec` (H.264 High/High10/4:2:2/4:4:4/GBRP, HEVC, VP8/VP9, AV1 via `libdav1d`); AVX2 `HBlock16` + fused UV downscaling, NV12 packing & BGRA fallback, `Weak` duplicate-frame skip, pre-convert `FpsGate` | ✅ CPU unit & synthetic codec suite |
| Background video optimizer (`optimize.rs`: RAM `memfd` LRU + optional `optimize_cache_dir` atomic disk LRU, `refs=1 bf=0` H.264, `fps` bake-in, seamless hot-swap) | ✅ CPU unit & live integration tests |
| GLES 3.00 NV12 shader (`shim/paint_nv12.cpp`, 1-tap/4-tap `u_filterOff`), 2-plane `OPAQUE_FD` & DMA-BUF import (6-slot LRU), adaptive 1-slot + `GLsync` CPU NV12 | ✅ builds cleanly, falls back to BGRA on HDR/non-GLES3 |
| Vulkan Video (`gpu-helper` ABI v7, `vk-sys` + `vk-core`, zero CUDA, `QF 3` direct `OPAQUE_FD` NV12 `<= 1.5x`, `VkSemaphore` compute handoff, pace-before-convert, `nsc_vk_drop_ready`, 2-slot hysteresis ring) | ✅ pure-CPU unit suite + live NVIDIA/AMD testing |
| VA-API (`gpu-helper` ABI v7 on split `cros-codecs-vaapi`, pruned `cros-libva`, pure dlopen `libva` + `libgbm`) | ✅ H.264, VP9, AV1 on AMD iGPU (radeonsi), 8-bit |
| NVDEC (opt-in `make NSC_NVDEC=1`, dlopen `libcuda`/`libnvcuvid`) | ⚠️ builds, struct layouts checked against ffnvcodec-headers |
| Microsecond repaint pump (`nsc_next_frame_us`, `FpsGate`) | ✅ `tests/e2e/pump.sh`: 10 and 30 fps covers, a still |
| `shim/` (0.57.x) | ✅ builds and runs on 0.57.0..0.57.2+ |
| Together with gloview | ✅ `tests/e2e/with-gloview.sh`: both load orders, unload/reload, overview tiles |
| Unload/load, leaks | ✅ `tests/e2e/run.sh`: 8 cycles, threads and RSS stable |
| Packaging: hyprpm, Arch PKGBUILD, Nix flake (zero `nasm`/`libva`/`gbm` build deps, single `ffmpeg` CPU/opt dep, verified `NSC_LIB_*` + `NSC_FFMPEG_BIN` paths) | ✅ makepkg; nix build against 0.57.0 in CI; hyprpm pins 0.56.x |

## What to check on a real machine

- Vulkan Video on NVIDIA/AMD/Intel (`backend = "vulkan"`, `NOSHARE_COVER_DEBUG`) and VA-API on Intel/AMD (`backend = "vaapi"`);
- 2-plane NV12 DMA-BUF import on NVIDIA/AMD/Intel (`from video memory ... imported: ok`);
- long video runs (hours): Hyprland RSS, VRAM, and fd count stay flat;
- two GPUs with `gpu_device`;
- portal-based capture (OBS, Discord) on a static monitor while working on another one.
