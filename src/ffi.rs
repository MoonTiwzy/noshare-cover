//! C ABI for the C++ shim (`shim/`). Declared in `include/noshare_cover.h`.
//!
//! Rules:
//! - no panic crosses the boundary (`guard`), otherwise all of Hyprland goes down;
//! - all state is a single `Registry` behind a mutex; calls come from the render
//!   thread, so the mutex is cheap and guards against races with decode threads;
//! - pointers in `nsc_frame` are valid until `nsc_end_frame` of the same frame.

use std::ffi::{CStr, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

use crate::config::{RawSettings, Settings};
use crate::extra;
use crate::frame::{DRM_FORMAT_ARGB8888, FrameData};
use crate::registry::Registry;

static STATE: Mutex<Option<Registry>> = Mutex::new(None);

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
    pub speed: f64,
    pub backend: *const c_char,
    pub gpu_device: *const c_char,
    /// Device number (`st_rdev`) of the DRM node the compositor draws with, 0 if unknown.
    pub render_dev: u64,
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
}

pub const NSC_FRAME_NONE: u32 = 0;
pub const NSC_FRAME_CPU: u32 = 1;
pub const NSC_FRAME_DMABUF: u32 = 2;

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
    /// CPU: bytes per row, pixels are premultiplied BGRA (`fourcc` = ARGB8888).
    pub stride: u32,
    pub pixels: *const u8,
    pub fourcc: u32,
    pub modifier: u64,
    pub plane_count: u32,
    pub planes: [NscPlane; 4],
    /// dma-buf: the same number for the same memory (0 = unknown), see `DmaBufFrame`.
    pub buffer_id: u64,
}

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
    /// 0 = black, 1 = cover of `window`
    pub fill: u32,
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
            speed: s.speed,
            backend: unsafe { str_or_empty(s.backend) },
            gpu_device: unsafe { str_or_empty(s.gpu_device) },
            render_dev: s.render_dev,
        };
        let (settings, err) = Settings::from_raw(&raw);
        if let Some(reg) = state().as_mut() {
            reg.set_settings(settings, err);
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
        let play = reg.default_play().with_rule(
            unsafe { opt_str(req.rule_path) },
            unsafe { opt_str(req.rule_speed) },
            unsafe { opt_str(req.rule_loop) },
        );
        reg.warm_sized(&play, (req.width, req.height), Instant::now());
    })
}

/// Cover for a window. `false` means nothing to draw; `out.cover_id` is set even then
/// if the cover exists and only has no frame yet (see `nsc_next_frame_ms`).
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
                out.kind = NSC_FRAME_CPU;
                out.width = f.width;
                out.height = f.height;
                out.stride = f.stride;
                out.pixels = f.pixels.as_ptr();
                out.fourcc = DRM_FORMAT_ARGB8888;
            }
            #[cfg(target_os = "linux")]
            FrameData::DmaBuf(d) => {
                use std::os::fd::AsRawFd;
                if d.planes.len() > out.planes.len() {
                    return false;
                }
                out.kind = NSC_FRAME_DMABUF;
                out.width = d.width;
                out.height = d.height;
                out.fourcc = d.fourcc;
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
            }
        }
        true
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn nsc_end_frame() {
    guard((), || {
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
        state()
            .as_mut()
            .is_some_and(|reg| reg.gc(force, Instant::now()))
    })
}

/// Milliseconds until cover `id` has something new to show: 0 = it has it now, -1 = no
/// such cover. Rounded up, so waiting that long is enough. A cover whose picture doesn't
/// change by itself (a still, a video that ended, a missing or broken file) is due when
/// its file is looked at next: asking is what looks at it on a still screen, and it is 0
/// only once there is a new picture. Asked by the id it had before its file was opened
/// again, it is 0: that box still shows the earlier picture. The shim repaints a captured
/// monitor by this; asking also keeps a video decoding between two frames, so the shim
/// asks for as long as the cover is shown.
#[unsafe(no_mangle)]
pub extern "C" fn nsc_next_frame_ms(id: u64) -> i32 {
    guard(-1, || {
        let wait = state()
            .as_mut()
            .and_then(|r| r.next_frame_in(id, Instant::now()));
        match wait {
            None => -1,
            Some(d) => i32::try_from(d.as_micros().div_ceil(1000)).unwrap_or(i32::MAX),
        }
    })
}

/// The frame of cover `id` came in video memory and the compositor couldn't make a
/// texture of it: the cover hands out pixels from now on (and has no frame until the
/// next one is decoded).
#[unsafe(no_mangle)]
pub extern "C" fn nsc_refuse_video_memory(id: u64) {
    guard((), || {
        if let Some(reg) = state().as_mut() {
            reg.refuse_video_memory(id);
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
        assert_eq!(offset_of!(NscFrame, modifier), 48);
        assert_eq!(offset_of!(NscFrame, planes), 60);
        assert_eq!(size_of::<NscPlane>(), 12);
        assert_eq!(size_of::<NscSettings>(), 48);
        assert_eq!(offset_of!(NscSettings, render_dev), 40);
        assert_eq!(offset_of!(NscSettings, speed), 16);
        assert_eq!(size_of::<NscPlayRequest>(), 32);
        assert_eq!(offset_of!(NscPlayRequest, width), 24);
        assert_eq!(size_of::<NscExtraRect>(), 56);
        assert_eq!(offset_of!(NscExtraRect, fill), 48);
        assert_eq!(size_of::<crate::hyprctl::NscWindowInfo>(), 32);
        assert_eq!(offset_of!(crate::hyprctl::NscWindowInfo, hidden), 24);
        assert_eq!(size_of::<crate::extra::CRect>(), 56);
        assert_eq!(offset_of!(crate::extra::CRect, window), 40);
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
            speed: 1.0,
            backend: backend.as_ptr(),
            gpu_device: std::ptr::null(),
            render_dev: 0,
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
        let still = nsc_next_frame_ms(out.cover_id);
        assert!(
            (1..=1000).contains(&still),
            "a still: nothing to repaint, its file is looked at again within a second ({still})"
        );
        assert_eq!(nsc_next_frame_ms(out.cover_id + 1000), -1, "no such cover");
        nsc_end_frame();

        // window rule with a missing file -> nothing to draw + a notification
        let missing = CString::new("/definitely/missing.gif").unwrap();
        let req2 = NscPlayRequest {
            rule_path: missing.as_ptr(),
            rule_speed: std::ptr::null(),
            rule_loop: std::ptr::null(),
            width: 0,
            height: 0,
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
