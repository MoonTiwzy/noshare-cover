//! C ABI for the C++ shim (`shim/`). Declared in `include/noshare_cover.h`.
//!
//! Rules:
//! - no panic crosses the boundary (`guard`), otherwise all of Hyprland goes down;
//! - all state is a single `Registry` behind a mutex; calls come from the render
//!   thread, so the mutex is cheap and guards against races with decode threads;
//! - pointers in `nsc_frame` are valid until `nsc_end_frame` of the same frame.

use std::ffi::{CStr, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
#[cfg(target_os = "linux")]
use std::sync::Arc;
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

use crate::config::{RawSettings, Settings};
use crate::extra;
#[cfg(target_os = "linux")]
use crate::frame::DmaBufFrame;
use crate::frame::{
    ColorMatrix, CpuFormat, DRM_FORMAT_ARGB8888, DRM_FORMAT_NV12, DRM_FORMAT_XRGB8888, FrameData,
};
use crate::registry::Registry;

static STATE: Mutex<Option<Registry>> = Mutex::new(None);

/// Color matrix tags matching `NSC_COLOR_MATRIX_*` in `include/noshare_cover.h`.
pub const NSC_COLOR_MATRIX_BT601: u8 = 0;
pub const NSC_COLOR_MATRIX_BT709: u8 = 1;
pub const NSC_COLOR_MATRIX_BT2020: u8 = 2;

/// Color range tags matching `NSC_COLOR_RANGE_*` in `include/noshare_cover.h`.
pub const NSC_COLOR_RANGE_LIMITED: u8 = 0;
pub const NSC_COLOR_RANGE_FULL: u8 = 1;

const MAX_NV12_MODIFIERS: usize = 4096;
const MAX_GL_DEVICE_UUIDS: usize = 32;

#[cfg(target_os = "linux")]
const MAX_DEFERRED_PINNED: usize = 32;

#[cfg(target_os = "linux")]
struct DeferredState {
    frame_active: Vec<(u64, Arc<DmaBufFrame>)>,
    pinned: Vec<(u64, u64, Arc<DmaBufFrame>)>,
    next_token: u64,
}

#[cfg(target_os = "linux")]
impl DeferredState {
    const fn new() -> Self {
        Self {
            frame_active: Vec::new(),
            pinned: Vec::new(),
            next_token: 0,
        }
    }
}

#[cfg(target_os = "linux")]
static DEFERRED: Mutex<DeferredState> = Mutex::new(DeferredState::new());

#[cfg(target_os = "linux")]
fn remember_frame_dmabuf(cover_id: u64, frame: Arc<DmaBufFrame>) {
    let mut dropped = None;
    {
        let mut st = DEFERRED.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, slot)) = st.frame_active.iter_mut().find(|(id, _)| *id == cover_id) {
            dropped = Some(std::mem::replace(slot, frame));
        } else {
            st.frame_active.push((cover_id, frame));
        }
    }
    drop(dropped);
}

#[cfg(target_os = "linux")]
fn clear_frame_dmabufs() {
    let dropped = {
        let mut st = DEFERRED.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut st.frame_active)
    };
    drop(dropped);
}

#[cfg(not(target_os = "linux"))]
fn clear_frame_dmabufs() {}

#[cfg(target_os = "linux")]
fn clear_frame_dmabuf_cover(cover_id: u64) {
    let mut dropped = Vec::new();
    {
        let mut st = DEFERRED.lock().unwrap_or_else(|e| e.into_inner());
        let mut i = 0;
        while i < st.frame_active.len() {
            if st.frame_active[i].0 == cover_id {
                dropped.push(st.frame_active.swap_remove(i).1);
            } else {
                i += 1;
            }
        }
    }
    drop(dropped);
}

#[cfg(not(target_os = "linux"))]
fn clear_frame_dmabuf_cover(_cover_id: u64) {}

#[cfg(target_os = "linux")]
fn clear_pinned_deferred() {
    let dropped = {
        let mut st = DEFERRED.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut st.pinned)
    };
    drop(dropped);
}

#[cfg(target_os = "linux")]
fn clear_pinned_cover(cover_id: u64) {
    let mut dropped = Vec::new();
    {
        let mut st = DEFERRED.lock().unwrap_or_else(|e| e.into_inner());
        let mut j = 0;
        while j < st.pinned.len() {
            if st.pinned[j].0 == cover_id {
                dropped.push(st.pinned.remove(j).2);
            } else {
                j += 1;
            }
        }
    }
    drop(dropped);
}

#[cfg(target_os = "linux")]
fn clear_all_deferred() {
    let (a, b) = {
        let mut st = DEFERRED.lock().unwrap_or_else(|e| e.into_inner());
        (
            std::mem::take(&mut st.frame_active),
            std::mem::take(&mut st.pinned),
        )
    };
    drop(a);
    drop(b);
}

#[cfg(not(target_os = "linux"))]
fn clear_all_deferred() {}

fn color_matrix_u8(m: ColorMatrix) -> u8 {
    match m {
        ColorMatrix::Bt601 => NSC_COLOR_MATRIX_BT601,
        ColorMatrix::Bt709 => NSC_COLOR_MATRIX_BT709,
        ColorMatrix::Bt2020 => NSC_COLOR_MATRIX_BT2020,
        ColorMatrix::Identity => NSC_COLOR_MATRIX_BT709,
    }
}

#[cfg(target_os = "linux")]
fn normalize_color_matrix(raw: u8, height: u32) -> u8 {
    match raw {
        NSC_COLOR_MATRIX_BT601 | NSC_COLOR_MATRIX_BT709 | NSC_COLOR_MATRIX_BT2020 => raw,
        _ if height >= 720 => NSC_COLOR_MATRIX_BT709,
        _ => NSC_COLOR_MATRIX_BT601,
    }
}

pub(crate) fn state() -> MutexGuard<'static, Option<Registry>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn guard<T>(fallback: T, f: impl FnOnce() -> T) -> T {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(fallback)
}

/// NULL and non-UTF-8 become an empty string, meaning "not set".
unsafe fn str_or_empty<'a>(p: *const c_char) -> &'a str {
    if p.is_null() {
        return "";
    }
    unsafe { CStr::from_ptr(p) }.to_str().unwrap_or("")
}

pub(crate) unsafe fn opt_str<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        None
    } else {
        unsafe { CStr::from_ptr(p) }.to_str().ok()
    }
}

#[repr(C)]
pub struct NscSettings {
    pub path_cover: *const c_char,
    pub looped: bool,
    /// `path_cover` is an effect ("blur", "transparent"), not a file.
    pub no_file: bool,
    /// Compositor supports direct GLES NV12 (R8+RG8) CPU covers.
    pub cpu_nv12: bool,
    /// Non-zero enables background optimization of heavy video covers.
    pub optimize: u8,
    /// Output frame-rate cap (`0` = native/unlimited, clamped `0..=240`).
    pub max_fps: u16,
    pub speed: f64,
    pub backend: *const c_char,
    pub gpu_device: *const c_char,
    /// Device number (`st_rdev`) of the DRM node the compositor draws with, 0 if unknown.
    pub render_dev: u64,
    /// Optional persistent cache dir for optimized videos (NULL or "" = RAM-only memfd).
    pub optimize_cache_dir: *const c_char,
}

/// Overrides from a window rule (NULL = field not set in the rule) and the size the
/// cover is drawn at, in capture pixels (0 = at its own size).
#[repr(C)]
pub struct NscPlayRequest {
    pub rule_path: *const c_char,
    pub rule_speed: *const c_char,
    pub rule_loop: *const c_char,
    pub width: u32,
    pub height: u32,
    pub rule_fps: *const c_char,
}

pub const NSC_FRAME_NONE: u32 = 0;
pub const NSC_FRAME_CPU: u32 = 1;
pub const NSC_FRAME_DMABUF: u32 = 2;
pub const NSC_FRAME_OPAQUE_FD: u32 = 3;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct NscPlane {
    pub fd: i32,
    pub offset: u32,
    pub stride: u32,
}

#[repr(C)]
pub struct NscFrame {
    pub cover_id: u64,
    pub generation: u64,
    pub kind: u32,
    pub width: u32,
    pub height: u32,
    /// CPU BGRA: bytes per row; CPU NV12: Y plane stride (also in `planes[0].stride`).
    pub stride: u32,
    pub pixels: *const u8,
    pub fourcc: u32,
    /// `NSC_COLOR_MATRIX_*` (0 = BT.601, 1 = BT.709, 2 = BT.2020).
    pub color_matrix: u8,
    /// `NSC_COLOR_RANGE_*` (0 = limited, 1 = full).
    pub color_range: u8,
    pub _pad0: [u8; 2],
    pub modifier: u64,
    pub plane_count: u32,
    pub planes: [NscPlane; 4],
    /// dma-buf: the same number for the same memory (0 = unknown), see `DmaBufFrame`.
    pub buffer_id: u64,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<NscFrame>() == 120);
    assert!(std::mem::offset_of!(NscFrame, pixels) == 32);
    assert!(std::mem::offset_of!(NscFrame, fourcc) == 40);
    assert!(std::mem::offset_of!(NscFrame, color_matrix) == 44);
    assert!(std::mem::offset_of!(NscFrame, color_range) == 45);
    assert!(std::mem::offset_of!(NscFrame, modifier) == 48);
    assert!(std::mem::offset_of!(NscFrame, planes) == 60);
    assert!(std::mem::offset_of!(NscFrame, buffer_id) == 112);
    assert!(std::mem::size_of::<NscPlane>() == 12);
    assert!(std::mem::size_of::<NscSettings>() == 56);
    assert!(std::mem::offset_of!(NscSettings, cpu_nv12) == 10);
    assert!(std::mem::offset_of!(NscSettings, optimize) == 11);
    assert!(std::mem::offset_of!(NscSettings, max_fps) == 12);
    assert!(std::mem::offset_of!(NscSettings, speed) == 16);
    assert!(std::mem::offset_of!(NscSettings, render_dev) == 40);
    assert!(std::mem::offset_of!(NscSettings, optimize_cache_dir) == 48);
    assert!(std::mem::size_of::<NscPlayRequest>() == 40);
    assert!(std::mem::offset_of!(NscPlayRequest, width) == 24);
    assert!(std::mem::offset_of!(NscPlayRequest, rule_fps) == 32);
};

impl NscFrame {
    fn empty() -> Self {
        Self {
            cover_id: 0,
            generation: 0,
            kind: NSC_FRAME_NONE,
            width: 0,
            height: 0,
            stride: 0,
            pixels: std::ptr::null(),
            fourcc: 0,
            color_matrix: NSC_COLOR_MATRIX_BT709,
            color_range: NSC_COLOR_RANGE_LIMITED,
            _pad0: [0; 2],
            modifier: 0,
            plane_count: 0,
            planes: [NscPlane::default(); 4],
            buffer_id: 0,
        }
    }
}

/// Rect from another plugin, as the shim draws it.
#[repr(C)]
pub struct NscExtraRect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    pub rounding: f64,
    /// Hyprland window address to fill with its cover, 0 = none
    pub window: u64,
    /// 0 = black, 1 = cover of `window`, 2 = `window` itself over the covers before it
    pub fill: u32,
    pub group: u32,
    pub brightness: f64,
    pub flags: u32,
}

#[unsafe(no_mangle)]
pub extern "C" fn nsc_init() -> bool {
    guard(false, || {
        *state() = Some(Registry::default());
        true
    })
}

/// Unload: close all sources (join video threads), clear extra rects.
#[unsafe(no_mangle)]
pub extern "C" fn nsc_shutdown() {
    guard((), || {
        clear_all_deferred();
        let reg = state().take();
        drop(reg);
        extra::reset();
    })
}

/// # Safety
/// `s` is a valid pointer to `NscSettings` for the duration of the call (or NULL).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nsc_set_settings(s: *const NscSettings) {
    guard((), || {
        let Some(s) = (unsafe { s.as_ref() }) else {
            return;
        };
        let raw = RawSettings {
            path_cover: unsafe { str_or_empty(s.path_cover) },
            looped: s.looped,
            no_file: s.no_file,
            cpu_nv12: s.cpu_nv12,
            optimize: s.optimize != 0,
            max_fps: s.max_fps,
            speed: s.speed,
            backend: unsafe { str_or_empty(s.backend) },
            gpu_device: unsafe { str_or_empty(s.gpu_device) },
            render_dev: s.render_dev,
            optimize_cache_dir: unsafe { str_or_empty(s.optimize_cache_dir) },
        };
        let (settings, err) = Settings::from_raw(&raw);
        let reset = {
            let mut guard = state();
            if let Some(reg) = guard.as_mut() {
                let before = reg.epoch();
                reg.set_settings(settings, err);
                reg.epoch() != before
            } else {
                false
            }
        };
        if reset {
            clear_all_deferred();
        }
    })
}

/// Bumped on every cover reset. When it changes, drop all your textures.
#[unsafe(no_mangle)]
pub extern "C" fn nsc_epoch() -> u64 {
    guard(0, || state().as_ref().map_or(0, Registry::epoch))
}

#[unsafe(no_mangle)]
pub extern "C" fn nsc_begin_frame() {
    guard((), || {
        if let Some(reg) = state().as_mut() {
            reg.begin_frame();
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nsc_set_wait_first(wait: bool) {
    guard((), || {
        if let Some(reg) = state().as_mut() {
            reg.set_wait_first(wait);
        }
    })
}

/// Start opening the cover for a window ahead of the first capture (the shim
/// calls this when a window or layer gets its no_screen_share rules).
///
/// # Safety
/// `req` is a valid pointer for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nsc_prewarm(req: *const NscPlayRequest) {
    guard((), || {
        let Some(req) = (unsafe { req.as_ref() }) else {
            return;
        };
        let mut guard = state();
        let Some(reg) = guard.as_mut() else {
            return;
        };
        let (play, warn) = reg.default_play().with_rule_full(
            unsafe { opt_str(req.rule_path) },
            unsafe { opt_str(req.rule_speed) },
            unsafe { opt_str(req.rule_loop) },
            unsafe { opt_str(req.rule_fps) },
        );
        if let Some(msg) = warn {
            reg.notifier().push(msg);
        }
        reg.warm_sized(&play, (req.width, req.height), Instant::now());
    })
}

/// Cover for a window. `false` means nothing to draw; `out.cover_id` is set even then
/// if the cover exists and only has no frame yet (see `nsc_next_frame_us`).
///
/// # Safety
/// `req` and `out` are valid pointers for the duration of the call. Data in `out`
/// (pixels, fd) is valid until `nsc_end_frame`; don't close the fd or take
/// ownership of it: `dup()` it when importing into EGL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nsc_resolve(req: *const NscPlayRequest, out: *mut NscFrame) -> bool {
    guard(false, || {
        let (Some(req), Some(out)) = (unsafe { req.as_ref() }, unsafe { out.as_mut() }) else {
            return false;
        };
        *out = NscFrame::empty();

        let mut guard = state();
        let Some(reg) = guard.as_mut() else {
            return false;
        };
        let view = match reg.resolve_rule(
            unsafe { opt_str(req.rule_path) },
            unsafe { opt_str(req.rule_speed) },
            unsafe { opt_str(req.rule_loop) },
            unsafe { opt_str(req.rule_fps) },
            (req.width, req.height),
            Instant::now(),
        ) {
            Ok(view) => view,
            Err(id) => {
                out.cover_id = id;
                return false;
            }
        };

        out.cover_id = view.id;
        out.generation = view.frame.generation;
        match &view.frame.data {
            FrameData::Cpu(f) => {
                if f.width == 0 || f.height == 0 || f.pixels.is_empty() {
                    return false;
                }
                out.kind = NSC_FRAME_CPU;
                out.width = f.width;
                out.height = f.height;
                out.stride = f.stride;
                out.pixels = f.pixels.as_ptr();
                match f.format {
                    CpuFormat::Bgra8 { opaque } => {
                        out.fourcc = if opaque {
                            DRM_FORMAT_XRGB8888
                        } else {
                            DRM_FORMAT_ARGB8888
                        };
                        out.color_matrix = NSC_COLOR_MATRIX_BT709;
                        out.color_range = NSC_COLOR_RANGE_FULL;
                        out.plane_count = 0;
                    }
                    CpuFormat::Nv12 {
                        uv_offset,
                        uv_stride,
                        matrix,
                        full_range,
                    } => {
                        out.fourcc = DRM_FORMAT_NV12;
                        out.color_matrix = color_matrix_u8(matrix);
                        out.color_range = if full_range {
                            NSC_COLOR_RANGE_FULL
                        } else {
                            NSC_COLOR_RANGE_LIMITED
                        };
                        out.plane_count = 2;
                        out.planes[0] = NscPlane {
                            fd: -1,
                            offset: 0,
                            stride: f.stride,
                        };
                        out.planes[1] = NscPlane {
                            fd: -1,
                            offset: uv_offset,
                            stride: uv_stride,
                        };
                    }
                }
            }
            #[cfg(target_os = "linux")]
            FrameData::DmaBuf(d) => {
                use std::os::fd::AsRawFd;
                if d.width == 0
                    || d.height == 0
                    || d.planes.is_empty()
                    || d.planes.len() > out.planes.len()
                {
                    return false;
                }
                out.kind = if d.is_opaque_fd {
                    NSC_FRAME_OPAQUE_FD
                } else {
                    NSC_FRAME_DMABUF
                };
                out.width = d.width;
                out.height = d.height;
                out.fourcc = d.fourcc;
                out.color_matrix = normalize_color_matrix(d.color_matrix, d.height);
                out.color_range = u8::from(d.color_range != 0);
                out.modifier = d.modifier;
                out.buffer_id = d.buffer;
                out.plane_count = d.planes.len() as u32;
                for (dst, p) in out.planes.iter_mut().zip(&d.planes) {
                    *dst = NscPlane {
                        fd: p.fd.as_raw_fd(),
                        offset: p.offset,
                        stride: p.stride,
                    };
                }
                remember_frame_dmabuf(view.id, Arc::clone(d));
            }
        }
        true
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nsc_end_frame() {
    guard((), || {
        clear_frame_dmabufs();
        if let Some(reg) = state().as_mut() {
            reg.end_frame(Instant::now());
        }
    })
}

/// Evict unused covers (or all covers when `force` is true) and reap retired workers.
/// Returns `true` while any covers or background workers still remain.
#[unsafe(no_mangle)]
pub extern "C" fn nsc_gc(force: bool) -> bool {
    guard(false, || {
        if force {
            clear_all_deferred();
        }
        state()
            .as_mut()
            .is_some_and(|reg| reg.gc(force, Instant::now()))
    })
}

/// Microseconds until cover `id` has something new to show: 0 = it has it now, -1 = no
/// such cover or permanently failed. Rounded up to whole microseconds so waiting that
/// long is always enough. A cover whose picture doesn't change by itself (a still, a
/// missing file) is due when its file is looked at next: asking is what looks at it on a
/// still screen, and it is 0 only once there is a new picture. Asked by the id it had
/// before its file was opened again, it is 0: that box still shows the earlier picture.
/// The shim repaints a captured monitor by this; asking also keeps a video decoding
/// between two frames, so the shim asks for as long as the cover is shown.
#[unsafe(no_mangle)]
pub extern "C" fn nsc_next_frame_us(id: u64) -> i64 {
    guard(-1, || {
        let wait = state()
            .as_mut()
            .and_then(|r| r.next_frame_in(id, Instant::now()));
        match wait {
            None => -1,
            Some(d) => i64::try_from(d.as_nanos().div_ceil(1000)).unwrap_or(i64::MAX),
        }
    })
}

/// The frame of cover `id` came in video memory and the compositor couldn't make a
/// texture of it: the cover hands out pixels from now on (and has no frame until the
/// next one is decoded).
#[unsafe(no_mangle)]
pub extern "C" fn nsc_refuse_video_memory(id: u64) {
    guard((), || {
        // Only clear the unsubmitted active-frame entry; keep already-fenced `pinned`
        // frames alive until their GLsync completes on any other monitor still reading them.
        clear_frame_dmabuf_cover(id);
        if let Some(reg) = state().as_mut() {
            reg.refuse_video_memory(id);
        }
    })
}

/// The CPU NV12 frame of cover `id` couldn't be rendered via the GLES NV12 shader
/// (or hit a non-sRGB/HDR target): the cover emits BGRA8 pixels from now on.
#[unsafe(no_mangle)]
pub extern "C" fn nsc_refuse_cpu_nv12(id: u64) {
    guard((), || {
        if let Some(reg) = state().as_mut() {
            reg.refuse_cpu_nv12(id);
        }
    })
}

/// Advertise DRM format modifiers supported by EGL for both `DRM_FORMAT_R8` and
/// `DRM_FORMAT_GR88` (`external_only == false`). Empty / NULL disables 2-plane NV12 DMA-BUF.
///
/// # Safety
/// When `mods` is non-NULL and `count > 0`, `mods` points to at least `count` valid `u64`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nsc_set_nv12_modifiers(mods: *const u64, count: usize) {
    guard((), || {
        let list = if mods.is_null() || count == 0 {
            Vec::new()
        } else {
            let n = count.min(MAX_NV12_MODIFIERS);
            unsafe { std::slice::from_raw_parts(mods, n) }.to_vec()
        };
        if let Some(reg) = state().as_mut() {
            reg.set_nv12_modifiers(list);
        }
    })
}

/// Advertise the compositor GL driver UUID (16 bytes) and device UUIDs (`device_count * 16`
/// bytes) for `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT` interop matching.
///
/// # Safety
/// When `driver_uuid` is non-NULL, it points to 16 valid bytes. When `device_uuids` is
/// non-NULL and `device_count > 0`, it points to `device_count.min(32) * 16` valid bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nsc_set_gl_uuids(
    driver_uuid: *const u8,
    device_uuids: *const u8,
    device_count: usize,
) {
    guard((), || {
        if driver_uuid.is_null() {
            return;
        }
        let mut driver = [0u8; 16];
        let raw_driver = unsafe { std::slice::from_raw_parts(driver_uuid, 16) };
        driver.copy_from_slice(raw_driver);
        let devices = if device_uuids.is_null() || device_count == 0 {
            Vec::new()
        } else {
            let n = device_count.min(MAX_GL_DEVICE_UUIDS);
            let bytes = unsafe { std::slice::from_raw_parts(device_uuids, n * 16) };
            bytes.as_chunks::<16>().0.to_vec()
        };
        if let Some(reg) = state().as_mut() {
            reg.set_gl_uuids(driver, devices);
        }
    })
}

/// Drain DMA-BUF `buffer_id`s destroyed/trimmed by GPU decoders so the shim immediately
/// destroys matching EGLImages/GL textures. Returns the number of IDs written (`<= cap`).
///
/// # Safety
/// When `out_ids` is non-NULL and `cap > 0`, `out_ids` points to at least `cap` writable `u64`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nsc_take_evicted_buffers(out_ids: *mut u64, cap: usize) -> usize {
    guard(0, || {
        if out_ids.is_null() || cap == 0 {
            return 0;
        }
        let slice = unsafe { std::slice::from_raw_parts_mut(out_ids, cap) };
        state()
            .as_mut()
            .map_or(0, |reg| reg.take_evicted_buffers(slice))
    })
}

/// Pin `cover_id`'s DMA-BUF frame resolved during the current render pass until the
/// compositor's `GLsync` fence completes and calls `nsc_release_deferred(cover_id, token)`.
/// Returns a non-zero monotonic token, or `0` if no DMA-BUF frame is active for `cover_id`.
#[unsafe(no_mangle)]
pub extern "C" fn nsc_defer_dmabuf_release(cover_id: u64) -> u64 {
    guard(0, || {
        #[cfg(target_os = "linux")]
        {
            let mut evicted = None;
            let token = {
                let mut st = DEFERRED.lock().unwrap_or_else(|e| e.into_inner());
                let Some((_, frame)) = st
                    .frame_active
                    .iter()
                    .find(|(id, _)| *id == cover_id)
                    .map(|(id, f)| (*id, Arc::clone(f)))
                else {
                    return 0;
                };
                st.next_token = st.next_token.wrapping_add(1).max(1);
                let tok = st.next_token;
                if let Some(existing) = st
                    .pinned
                    .iter_mut()
                    .find(|(id, _, pinned)| *id == cover_id && Arc::ptr_eq(pinned, &frame))
                {
                    // Same DMA-BUF frame drawn again (multi-window or repaint before
                    // earlier GLsync completed): advance its token to the newer draw so
                    // only one pin is held and the stale older token becomes a no-op.
                    existing.1 = tok;
                } else {
                    if st.pinned.len() >= MAX_DEFERRED_PINNED {
                        evicted = Some(st.pinned.remove(0).2);
                    }
                    st.pinned.push((cover_id, tok, frame));
                }
                tok
            };
            drop(evicted);
            token
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = cover_id;
            0
        }
    })
}

/// Release a deferred DMA-BUF token pinned by `nsc_defer_dmabuf_release`.
/// Passing `(0, 0)` releases every pinned token; passing `(cover_id, 0)` releases all
/// pinned tokens for `cover_id` without clearing the active render frame's `frame_active`.
#[unsafe(no_mangle)]
pub extern "C" fn nsc_release_deferred(cover_id: u64, token: u64) {
    guard((), || {
        #[cfg(target_os = "linux")]
        {
            if cover_id == 0 && token == 0 {
                clear_pinned_deferred();
                return;
            }
            if token == 0 {
                clear_pinned_cover(cover_id);
                return;
            }
            let dropped = {
                let mut st = DEFERRED.lock().unwrap_or_else(|e| e.into_inner());
                st.pinned
                    .iter()
                    .position(|(id, tok, _)| *id == cover_id && *tok == token)
                    .map(|idx| st.pinned.remove(idx).2)
            };
            drop(dropped);
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (cover_id, token);
        }
    })
}

/// Whether the cover is still alive (the shim evicts textures of dead ids).
#[unsafe(no_mangle)]
pub extern "C" fn nsc_cover_alive(id: u64) -> bool {
    guard(false, || {
        state()
            .as_ref()
            .is_some_and(|r| r.live_ids().any(|i| i == id))
    })
}

/// Pop one user notification. Returns the length without NUL;
/// 0 = no messages. Long messages are truncated at a char boundary.
///
/// # Safety
/// `buf` points to `cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nsc_take_notification(buf: *mut c_char, cap: usize) -> usize {
    guard(0, || {
        if buf.is_null() || cap == 0 {
            return 0;
        }
        let Some(msg) = state().as_mut().and_then(|r| r.notifier().pop()) else {
            return 0;
        };
        let mut n = msg.len().min(cap - 1);
        while !msg.is_char_boundary(n) {
            n -= 1;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(msg.as_ptr(), buf.cast::<u8>(), n);
            *buf.add(n) = 0;
        }
        n
    })
}

/// Fast lock-free check: whether any plugin currently holds extra rects on any monitor.
#[unsafe(no_mangle)]
pub extern "C" fn nsc_has_extra_rects() -> bool {
    guard(false, extra::has_any)
}

/// Whether another plugin's picture lies over every window of the monitor right now, so
/// that only its rects are covered and not the windows (see `extra::set_overlay`).
#[unsafe(no_mangle)]
pub extern "C" fn nsc_overlaid(monitor: i64) -> bool {
    guard(false, || extra::overlaid(monitor))
}

/// A new picture of the monitor is drawn: overlays have to be said again.
#[unsafe(no_mangle)]
pub extern "C" fn nsc_end_overlays(monitor: i64) {
    guard((), || extra::end_overlays(monitor));
}

/// The monitor is gone, and so is everything other plugins said about it.
#[unsafe(no_mangle)]
pub extern "C" fn nsc_forget_monitor(monitor: i64) {
    guard((), || extra::forget_monitor(monitor));
}

/// A capture draws the monitor anew for itself: what plugins say until `nsc_redraw_ends`
/// is about that picture (see `extra::redraw_begins`).
#[unsafe(no_mangle)]
pub extern "C" fn nsc_redraw_begins(monitor: i64) {
    guard((), || extra::redraw_begins(monitor));
}

#[unsafe(no_mangle)]
pub extern "C" fn nsc_redraw_ends() {
    guard((), extra::redraw_ends);
}

/// Extra rects for one monitor. Returns the total count (may exceed `cap`).
///
/// # Safety
/// `out` points to `cap` elements (or NULL when `cap == 0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nsc_extra_rects(
    monitor: i64,
    out: *mut NscExtraRect,
    cap: usize,
) -> usize {
    guard(0, || {
        extra::visit_monitor(monitor, |i, r| {
            if !out.is_null() && i < cap {
                unsafe {
                    *out.add(i) = NscExtraRect {
                        x: r.x,
                        y: r.y,
                        w: r.w,
                        h: r.h,
                        rounding: r.rounding,
                        window: r.window,
                        fill: r.fill as u32,
                        group: r.group,
                        brightness: r.brightness,
                        flags: r.flags,
                    }
                };
            }
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;
    use std::mem::{offset_of, size_of};

    /// Same numbers as the static_asserts in include/noshare_cover.h.
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn abi_layout() {
        assert_eq!(size_of::<NscFrame>(), 120);
        assert_eq!(offset_of!(NscFrame, buffer_id), 112);
        assert_eq!(offset_of!(NscFrame, pixels), 32);
        assert_eq!(offset_of!(NscFrame, fourcc), 40);
        assert_eq!(offset_of!(NscFrame, color_matrix), 44);
        assert_eq!(offset_of!(NscFrame, color_range), 45);
        assert_eq!(offset_of!(NscFrame, modifier), 48);
        assert_eq!(offset_of!(NscFrame, planes), 60);
        assert_eq!(size_of::<NscPlane>(), 12);
        assert_eq!(size_of::<NscSettings>(), 56);
        assert_eq!(offset_of!(NscSettings, cpu_nv12), 10);
        assert_eq!(offset_of!(NscSettings, optimize), 11);
        assert_eq!(offset_of!(NscSettings, max_fps), 12);
        assert_eq!(offset_of!(NscSettings, speed), 16);
        assert_eq!(offset_of!(NscSettings, render_dev), 40);
        assert_eq!(offset_of!(NscSettings, optimize_cache_dir), 48);
        assert_eq!(size_of::<NscPlayRequest>(), 40);
        assert_eq!(offset_of!(NscPlayRequest, width), 24);
        assert_eq!(offset_of!(NscPlayRequest, rule_fps), 32);
        assert_eq!(size_of::<NscExtraRect>(), 72);
        assert_eq!(offset_of!(NscExtraRect, fill), 48);
        assert_eq!(offset_of!(NscExtraRect, brightness), 56);
        assert_eq!(size_of::<crate::hyprctl::NscWindowInfo>(), 32);
        assert_eq!(offset_of!(crate::hyprctl::NscWindowInfo, hidden), 24);
        assert_eq!(size_of::<crate::extra::CRect>(), 56);
        assert_eq!(offset_of!(crate::extra::CRect, window), 40);
        assert_eq!(size_of::<crate::extra::CTile>(), 72);
        assert_eq!(offset_of!(crate::extra::CTile, group), 56);
        assert_eq!(offset_of!(crate::extra::CTile, brightness), 64);
    }

    #[test]
    fn new_ffi_null_and_uninit_guards() {
        let _serial = crate::extra::test_lock();
        nsc_shutdown();
        nsc_refuse_cpu_nv12(42);
        unsafe { nsc_set_nv12_modifiers(std::ptr::null(), 0) };
        unsafe { nsc_set_nv12_modifiers(std::ptr::null(), 8) };
        unsafe { nsc_set_gl_uuids(std::ptr::null(), std::ptr::null(), 0) };
        unsafe { nsc_set_gl_uuids(std::ptr::null(), std::ptr::null(), usize::MAX) };
        let dummy_driver = [0xAAu8; 16];
        unsafe { nsc_set_gl_uuids(dummy_driver.as_ptr(), std::ptr::null(), 4) };
        assert_eq!(
            unsafe { nsc_take_evicted_buffers(std::ptr::null_mut(), 0) },
            0
        );
        assert_eq!(
            unsafe { nsc_take_evicted_buffers(std::ptr::null_mut(), 4) },
            0
        );
        let mut ids = [0u64; 4];
        assert_eq!(unsafe { nsc_take_evicted_buffers(ids.as_mut_ptr(), 0) }, 0);
        assert_eq!(
            unsafe { nsc_take_evicted_buffers(ids.as_mut_ptr(), ids.len()) },
            0
        );
        assert_eq!(nsc_defer_dmabuf_release(99), 0);
        nsc_release_deferred(0, 0);
        nsc_release_deferred(99, 1);
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn deferred_release_preserves_frame_active_and_refuse_keeps_fenced_pin() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let _serial = crate::extra::test_lock();
        clear_all_deferred();
        let released = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&released);
        let fd = std::os::fd::OwnedFd::from(std::fs::File::open("/dev/null").unwrap());
        let frame = Arc::new(DmaBufFrame {
            width: 16,
            height: 16,
            fourcc: DRM_FORMAT_XRGB8888,
            modifier: 0,
            planes: vec![crate::frame::DmaBufPlane {
                fd,
                offset: 0,
                stride: 64,
            }],
            buffer: 7,
            is_opaque_fd: false,
            color_matrix: NSC_COLOR_MATRIX_BT709,
            color_range: NSC_COLOR_RANGE_FULL,
            release: Some(Box::new(move || flag.store(true, Ordering::Release))),
        });

        remember_frame_dmabuf(10, Arc::clone(&frame));
        drop(frame);

        // Clearing stale pinned tokens (e.g. syncEpoch) must NOT wipe `frame_active`.
        nsc_release_deferred(0, 0);
        let tok1 = nsc_defer_dmabuf_release(10);
        assert_ne!(tok1, 0, "frame_active must remain available for fencing");

        // Re-fencing the exact same Arc<DmaBufFrame> deduplicates the pin onto the newer
        // token: releasing the older token is a no-op and does not drop the frame early.
        let tok2 = nsc_defer_dmabuf_release(10);
        assert!(tok2 > tok1);
        assert_eq!(DEFERRED.lock().unwrap().pinned.len(), 1);
        nsc_release_deferred(10, tok1);
        assert!(
            !released.load(Ordering::Acquire),
            "older superseded token must not release frame still pinned by tok2"
        );

        // Refusing video memory mid-frame (e.g. on a second HDR monitor) must clear
        // `frame_active` without dropping the already-fenced `pinned` frame early.
        nsc_refuse_video_memory(10);
        assert_eq!(nsc_defer_dmabuf_release(10), 0);
        assert!(
            !released.load(Ordering::Acquire),
            "already-fenced pin must stay alive until GLsync completion"
        );

        // Once GLsync signals, releasing the latest token drops the last Arc and fires release().
        nsc_release_deferred(10, tok2);
        assert!(released.load(Ordering::Acquire));
        clear_all_deferred();
    }

    // Everything goes through global state, so it's one end-to-end scenario.
    #[test]
    fn full_lifecycle_through_c_abi() {
        // nsc_shutdown resets the extra-rect clients other tests are using
        let _serial = crate::extra::test_lock();
        let dir = std::env::temp_dir().join(format!("nsc-ffi-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let png = dir.join("c.png");
        crate::media::still::write_png(&png, 4, 3, &[0, 255, 0, 255].repeat(12));

        assert!(nsc_init());
        let path = CString::new(png.to_str().unwrap()).unwrap();
        let backend = CString::new("gpu").unwrap();
        let settings = NscSettings {
            path_cover: path.as_ptr(),
            looped: true,
            no_file: false,
            cpu_nv12: false,
            optimize: 1,
            max_fps: 0,
            speed: 1.0,
            backend: backend.as_ptr(),
            gpu_device: std::ptr::null(),
            render_dev: 0,
            optimize_cache_dir: std::ptr::null(),
        };
        unsafe { nsc_set_settings(&settings) };
        let epoch = nsc_epoch();
        assert!(epoch > 0);

        let req = NscPlayRequest {
            rule_path: std::ptr::null(),
            rule_speed: std::ptr::null(),
            rule_loop: std::ptr::null(),
            width: 0,
            height: 0,
            rule_fps: std::ptr::null(),
        };
        let mut out = NscFrame::empty();
        let end = || std::time::Instant::now() + std::time::Duration::from_secs(5);
        // covers are opened on a loader thread: resolve until the first frame lands
        let resolve = |req: &NscPlayRequest, out: &mut NscFrame| {
            let end = end();
            loop {
                nsc_begin_frame();
                if unsafe { nsc_resolve(req, out) } {
                    return true;
                }
                nsc_end_frame();
                if std::time::Instant::now() > end {
                    return false;
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        };
        // a cover that can't be drawn: resolve until the core says why, into buf
        let notified = |req: &NscPlayRequest, out: &mut NscFrame, buf: &mut [c_char]| {
            let end = end();
            loop {
                nsc_begin_frame();
                assert!(!unsafe { nsc_resolve(req, out) });
                nsc_end_frame();
                let n = unsafe { nsc_take_notification(buf.as_mut_ptr(), buf.len()) };
                if n > 0 || std::time::Instant::now() > end {
                    return n;
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        };
        assert!(resolve(&req, &mut out));
        assert_eq!(
            (out.kind, out.width, out.height, out.stride),
            (NSC_FRAME_CPU, 4, 3, 16)
        );
        let px = unsafe { std::slice::from_raw_parts(out.pixels, 4) };
        assert_eq!(px, &[0, 255, 0, 255]);
        assert!(nsc_cover_alive(out.cover_id));
        let still = nsc_next_frame_us(out.cover_id);
        assert!(
            (1..=1_000_000).contains(&still),
            "a still: nothing to repaint, its file is looked at again within a second ({still} us)"
        );
        assert_eq!(nsc_next_frame_us(out.cover_id + 1000), -1, "no such cover");
        nsc_end_frame();

        // window rule with a missing file -> nothing to draw + a notification
        let missing = CString::new("/definitely/missing.gif").unwrap();
        let req2 = NscPlayRequest {
            rule_path: missing.as_ptr(),
            rule_speed: std::ptr::null(),
            rule_loop: std::ptr::null(),
            width: 0,
            height: 0,
            rule_fps: std::ptr::null(),
        };
        let mut buf = [0 as c_char; 256];
        let n = notified(&req2, &mut out, &mut buf);
        assert!(n > 0);
        let msg = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_str().unwrap();
        assert!(msg.contains("file not found"), "{msg}");

        // same config: epoch stays the same
        unsafe { nsc_set_settings(&settings) };
        assert_eq!(nsc_epoch(), epoch);

        // tiny buffer: truncation at a UTF-8 boundary without panicking
        let long = CString::new("/nicht/vorhanden/übermäßig/langer/pfad/ñandú.gif").unwrap();
        let req3 = NscPlayRequest {
            rule_path: long.as_ptr(),
            rule_speed: std::ptr::null(),
            rule_loop: std::ptr::null(),
            width: 0,
            height: 0,
            rule_fps: std::ptr::null(),
        };
        let mut small = [0 as c_char; 8];
        let n = notified(&req3, &mut out, &mut small);
        assert!(n > 0 && n < 8);
        assert!(unsafe { CStr::from_ptr(small.as_ptr()) }.to_str().is_ok());

        // nsc_gc(true) evicts all covers and bumps epoch; nsc_set_wait_first loads cold cover
        let before_gc = nsc_epoch();
        assert!(
            !nsc_gc(true),
            "stills and failed entries need no close worker"
        );
        assert_eq!(nsc_epoch(), before_gc + 1);
        assert!(!nsc_has_extra_rects());
        nsc_set_wait_first(true);
        nsc_begin_frame();
        assert!(
            unsafe { nsc_resolve(&req, &mut out) },
            "cold PNG resolves on first frame with wait_first"
        );
        nsc_end_frame();

        nsc_shutdown();
        assert_eq!(nsc_epoch(), 0);
        assert!(
            !unsafe { nsc_resolve(&req, &mut out) },
            "after shutdown nothing resolves"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
