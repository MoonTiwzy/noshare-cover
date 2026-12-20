//! Unified GPU decode helper (Vulkan Video + VA-API) for noshare-cover.
//!
//! Loaded once from an embedded memfd via `dlopen`. Both `libvulkan.so.1` and
//! `libva.so.2` / `libva-drm.so.2` are opened lazily via `dlopen` so neither is
//! a hard `DT_NEEDED` dependency.

#![cfg_attr(not(target_os = "linux"), allow(unused))]

use std::ffi::{c_char, c_int, c_void};
use std::sync::atomic::{AtomicU64, Ordering};

/// ABI version shared between `gpu-helper` and the main `noshare-cover` plugin.
pub const NSC_GPU_ABI_VERSION: u32 = 7;
/// Backwards-compatible alias for [`NSC_GPU_ABI_VERSION`].
pub const NSC_GPU_ABI: u32 = NSC_GPU_ABI_VERSION;

/// Frame payload kind (`NscGpuFrame::kind`).
pub const NSC_KIND_DMABUF: u32 = 1;
pub const NSC_KIND_BGRA: u32 = 2;
pub const NSC_KIND_NV12: u32 = 3;
pub const NSC_KIND_P010: u32 = 4;
pub const NSC_KIND_OPAQUE_FD: u32 = 5;

/// Colour matrix tag (`NscGpuFrame::color_matrix`), matching `nsc_frame.color_matrix` 1:1.
pub const NSC_MATRIX_BT601: u8 = 0;
pub const NSC_MATRIX_BT709: u8 = 1;
pub const NSC_MATRIX_BT2020: u8 = 2;
pub const NSC_MATRIX_UNKNOWN: u8 = 0xFF;

/// Colour range tag (`NscGpuFrame::color_range`), matching `nsc_frame.color_range` 1:1.
pub const NSC_RANGE_LIMITED: u8 = 0;
pub const NSC_RANGE_FULL: u8 = 1;

/// VA-API codec IDs (matching `decode/vaapi.rs`).
pub const VA_CODEC_H264: u32 = 1;
pub const VA_CODEC_HEVC: u32 = 2;
pub const VA_CODEC_VP8: u32 = 3;
pub const VA_CODEC_VP9: u32 = 4;
pub const VA_CODEC_AV1: u32 = 5;

/// Vulkan Video codec IDs (matching `decode/vulkan.rs` and `vk::VkDecoder::open`).
pub const VK_CODEC_H264: u32 = 1;
pub const VK_CODEC_HEVC: u32 = 2;
pub const VK_CODEC_VP9: u32 = 3;
pub const VK_CODEC_AV1: u32 = 4;

/// Unified decoded frame passed synchronously to [`FrameCb`].
///
/// - `NSC_KIND_DMABUF`: 1..=4 DMA-BUF planes (`fds`, `offsets`, `strides`, `fourcc`, `modifier`).
///   Each `fd` is borrowed for the callback duration (caller must `dup` with `F_DUPFD_CLOEXEC`).
///   Memory remains valid until `token` is returned via release.
///   Supports both single-plane RGB (`XR24`/`XB24`, `num_planes = 1`) and 2-plane tiled
///   NV12 (`NV12`, `num_planes = 2`: `R8` + `GR88`).
/// - `NSC_KIND_BGRA`: premultiplied BGRA8 CPU readback in `plane0` with row pitch `strides[0]`.
/// - `NSC_KIND_NV12`: 8-bit semi-planar Y (`plane0`, `strides[0]`) + interleaved UV (`plane1`, `strides[1]`).
/// - `NSC_KIND_P010`: 10-bit MSB-aligned semi-planar Y (`plane0`, `strides[0]`) + interleaved UV (`plane1`, `strides[1]`).
/// - `NSC_KIND_OPAQUE_FD`: 2-plane `VK_IMAGE_TILING_OPTIMAL` NV12 (`R8` + `GR88`) exported via
///   `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT` (`fourcc = DRM_FORMAT_NV12`, `num_planes = 2`,
///   `fds[0..2]`, `offsets[0..2]`, `strides[0..2]` = allocation sizes in bytes,
///   `modifier = dedicated as u64`). Each `fd` is borrowed for the callback duration.
#[repr(C)]
pub struct NscGpuFrame {
    pub pts_us: i64,
    pub modifier: u64,
    pub token: u64,
    pub buffer_id: u64,
    pub plane0: *const u8,
    pub plane1: *const u8,
    pub width: u32,
    pub height: u32,
    pub kind: u32,
    pub fourcc: u32,
    pub num_planes: u32,
    pub fds: [c_int; 4],
    pub offsets: [u32; 4],
    pub strides: [u32; 4],
    pub color_matrix: u8,
    pub color_range: u8,
    pub _pad: [u8; 2],
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<NscGpuFrame>() == 120);
    assert!(std::mem::align_of::<NscGpuFrame>() == 8);
    assert!(std::mem::offset_of!(NscGpuFrame, pts_us) == 0);
    assert!(std::mem::offset_of!(NscGpuFrame, modifier) == 8);
    assert!(std::mem::offset_of!(NscGpuFrame, token) == 16);
    assert!(std::mem::offset_of!(NscGpuFrame, buffer_id) == 24);
    assert!(std::mem::offset_of!(NscGpuFrame, plane0) == 32);
    assert!(std::mem::offset_of!(NscGpuFrame, plane1) == 40);
    assert!(std::mem::offset_of!(NscGpuFrame, width) == 48);
    assert!(std::mem::offset_of!(NscGpuFrame, height) == 52);
    assert!(std::mem::offset_of!(NscGpuFrame, kind) == 56);
    assert!(std::mem::offset_of!(NscGpuFrame, fourcc) == 60);
    assert!(std::mem::offset_of!(NscGpuFrame, num_planes) == 64);
    assert!(std::mem::offset_of!(NscGpuFrame, fds) == 68);
    assert!(std::mem::offset_of!(NscGpuFrame, offsets) == 84);
    assert!(std::mem::offset_of!(NscGpuFrame, strides) == 100);
    assert!(std::mem::offset_of!(NscGpuFrame, color_matrix) == 116);
    assert!(std::mem::offset_of!(NscGpuFrame, color_range) == 117);
    assert!(std::mem::offset_of!(NscGpuFrame, _pad) == 118);
};

pub type FrameCb = unsafe extern "C" fn(user: *mut c_void, frame: *const NscGpuFrame);

static NEXT_BUFFER_ID: AtomicU64 = AtomicU64::new(1);

/// Process-wide monotonic DMA-BUF buffer ID (starts at 1, never resets on idle/reopen/resize).
/// Prevents stale texture-cache aliasing in the compositor shim's `g_textures[id].buffers`.
pub fn next_buffer_id() -> u64 {
    NEXT_BUFFER_ID.fetch_add(1, Ordering::Relaxed)
}

#[unsafe(no_mangle)]
pub extern "C" fn nsc_gpu_abi() -> u32 {
    NSC_GPU_ABI_VERSION
}

#[unsafe(no_mangle)]
pub extern "C" fn nsc_vaapi_abi() -> u32 {
    NSC_GPU_ABI_VERSION
}

/// Write a NUL-terminated UTF-8 string into `buf`, truncating cleanly on a char boundary.
pub(crate) fn write_err(buf: *mut c_char, len: usize, msg: &str) {
    if buf.is_null() || len == 0 {
        return;
    }
    let mut n = msg.len().min(len - 1);
    while n > 0 && !msg.is_char_boundary(n) {
        n -= 1;
    }
    // SAFETY: the caller provided a buffer of `len` bytes and `n < len`.
    unsafe {
        std::ptr::copy_nonoverlapping(msg.as_bytes().as_ptr(), buf.cast::<u8>(), n);
        *buf.add(n) = 0;
    }
}

/// Copy up to `cap` evicted buffer IDs from `buf` into `out_ids`, preserving any remainder.
///
/// # Safety
/// When `cap > 0` and `!out_ids.is_null()`, `out_ids` must be writable for `cap` `u64`s.
pub(crate) unsafe fn drain_evicted(buf: &mut Vec<u64>, out_ids: *mut u64, cap: usize) -> usize {
    if out_ids.is_null() || cap == 0 || buf.is_empty() {
        return 0;
    }
    let n = buf.len().min(cap);
    // SAFETY: caller guarantees `out_ids` is valid for `cap >= n` u64 elements.
    unsafe {
        std::ptr::copy_nonoverlapping(buf.as_ptr(), out_ids, n);
    }
    buf.drain(..n);
    n
}

/// A panic must not cross the C boundary.
pub(crate) fn guard<T>(fallback: T, f: impl FnOnce() -> T) -> T {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or(fallback)
}

/// Format a caught panic payload for the caller's error buffer.
pub(crate) fn panic_error(backend: &str, p: &(dyn std::any::Any + Send)) -> String {
    let text = p
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| p.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("unknown");
    format!("{backend} helper panicked: {text}")
}

#[cfg(feature = "vaapi")]
mod vaapi;
#[cfg(feature = "vaapi")]
pub use vaapi::*;

#[cfg(feature = "vulkan")]
pub use vk_sys;

#[cfg(all(feature = "vulkan", target_os = "linux"))]
pub mod vk;

#[cfg(all(feature = "vulkan", target_os = "linux"))]
mod vk_ffi {
    use super::*;
    use std::ffi::CStr;

    struct VkHandle {
        dec: vk::VkDecoder,
        err: String,
        pending_evicted: Vec<u64>,
    }

    fn cstr(p: *const c_char) -> Option<String> {
        if p.is_null() {
            return None;
        }
        // SAFETY: the caller passes a NUL-terminated C string.
        Some(unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
    }

    fn with_vk(h: *mut c_void, f: impl FnOnce(&mut VkHandle) -> Result<c_int, String>) -> c_int {
        // SAFETY: `h` comes from `nsc_vk_open` and has not been closed yet.
        let Some(handle) = (unsafe { h.cast::<VkHandle>().as_mut() }) else {
            return -1;
        };
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(handle))) {
            Ok(Ok(code)) => code,
            Ok(Err(e)) => {
                handle.err = e;
                -1
            }
            Err(p) => {
                handle.err = panic_error("Vulkan Video", &*p);
                -1
            }
        }
    }

    /// Open a Vulkan Video decoder. Returns NULL on error, writing the message into `err`.
    ///
    /// # Safety
    /// `node_path` is a NUL-terminated C string or NULL; `nv12_mods` is `nv12_mod_count`
    /// valid `u64`s or NULL; `gl_driver_uuid` is 16 readable bytes or NULL; `gl_device_uuids`
    /// is `gl_device_uuid_count * 16` readable bytes or NULL; `err` is `err_len` bytes or NULL.
    #[unsafe(no_mangle)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe extern "C" fn nsc_vk_open(
        render_dev: u64,
        node_path: *const c_char,
        codec: u32,
        _width: u32,
        _height: u32,
        export_dmabuf: u8,
        nv12_mods: *const u64,
        nv12_mod_count: usize,
        gl_driver_uuid: *const u8,
        gl_device_uuids: *const u8,
        gl_device_uuid_count: usize,
        err: *mut c_char,
        err_len: usize,
    ) -> *mut c_void {
        let Some(kind) = vk::VkCodec::from_abi_id(codec) else {
            write_err(
                err,
                err_len,
                &format!("unsupported Vulkan Video codec {codec}"),
            );
            return std::ptr::null_mut();
        };
        let render_dev = (render_dev != 0).then_some(render_dev);
        let node = cstr(node_path);
        let mods: Vec<u64> = if !nv12_mods.is_null() && nv12_mod_count > 0 {
            // SAFETY: caller provides `nv12_mod_count` valid u64 DRM modifiers.
            unsafe { std::slice::from_raw_parts(nv12_mods, nv12_mod_count.min(4096)) }.to_vec()
        } else {
            Vec::new()
        };
        let gl_uuids: Option<([u8; 16], Vec<[u8; 16]>)> = if !gl_driver_uuid.is_null()
            && !gl_device_uuids.is_null()
            && gl_device_uuid_count > 0
        {
            let count = gl_device_uuid_count.min(32);
            // SAFETY: caller provides 16 bytes for `gl_driver_uuid` and `count * 16` bytes for `gl_device_uuids`.
            let drv_slice = unsafe { std::slice::from_raw_parts(gl_driver_uuid, 16) };
            let mut driver = [0u8; 16];
            driver.copy_from_slice(drv_slice);
            let devs_slice = unsafe { std::slice::from_raw_parts(gl_device_uuids, count * 16) };
            let devices = devs_slice.as_chunks::<16>().0.to_vec();
            Some((driver, devices))
        } else {
            None
        };
        match std::panic::catch_unwind(|| {
            let mut dec = vk::VkDecoder::open_with_options(
                kind,
                render_dev,
                node.as_deref(),
                export_dmabuf != 0,
                false,
                None,
            )?;
            if !mods.is_empty() {
                dec.set_nv12_modifiers(&mods);
            }
            if let Some((driver, devices)) = gl_uuids {
                dec.set_gl_uuids(&driver, &devices);
            }
            Ok::<_, String>(dec)
        }) {
            Ok(Ok(dec)) => Box::into_raw(Box::new(VkHandle {
                dec,
                err: String::new(),
                pending_evicted: Vec::new(),
            }))
            .cast(),
            Ok(Err(e)) => {
                write_err(err, err_len, &e);
                std::ptr::null_mut()
            }
            Err(p) => {
                write_err(err, err_len, &panic_error("Vulkan Video", &*p));
                std::ptr::null_mut()
            }
        }
    }

    /// Feed one encoded packet into the DPB ready queue (converting immediately only on DPB
    /// overflow / DRC fallback). Returns `0` on success, `1` if the stream profile/extent
    /// is unsupported by Vulkan Video (detailed reason available via `nsc_vk_error`), or
    /// `-1` on fatal error.
    ///
    /// # Safety
    /// `h` comes from `nsc_vk_open`; `data` is `len` valid bytes; `cb` is invoked synchronously.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn nsc_vk_decode(
        h: *mut c_void,
        data: *const u8,
        len: usize,
        pts_us: i64,
        cb: FrameCb,
        user: *mut c_void,
    ) -> c_int {
        if data.is_null() || len == 0 {
            return 0;
        }
        // SAFETY: see the function contract.
        let bytes = unsafe { std::slice::from_raw_parts(data, len) };
        with_vk(h, |handle| {
            let status = handle.dec.decode(bytes, pts_us, |frame| {
                // SAFETY: `frame` is valid for the duration of the synchronous callback.
                unsafe { cb(user, frame) };
            })?;
            match status {
                vk::DecodeStatus::Ok | vk::DecodeStatus::NeedMoreData => {
                    handle.err.clear();
                    Ok(0)
                }
                vk::DecodeStatus::Unsupported => {
                    let detail = handle.dec.last_error();
                    handle.err = if detail.is_empty() {
                        "Vulkan Video: unsupported stream profile or resolution".to_owned()
                    } else {
                        detail.to_owned()
                    };
                    Ok(1)
                }
            }
        })
    }

    /// Peek the PTS (in microseconds) of the oldest decoded picture waiting in the DPB ready
    /// queue. Returns `1` and writes `*out_pts` when a picture is ready, `0` when empty, or
    /// `-1` on invalid handle / panic.
    ///
    /// # Safety
    /// `h` comes from `nsc_vk_open`; `out_pts` is a valid writable pointer or NULL.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn nsc_vk_next_ready_pts(h: *mut c_void, out_pts: *mut i64) -> c_int {
        with_vk(h, |handle| match handle.dec.next_ready_pts() {
            Some(pts) => {
                if !out_pts.is_null() {
                    // SAFETY: caller provided a valid writable `i64` pointer.
                    unsafe { *out_pts = pts };
                }
                Ok(1)
            }
            None => Ok(0),
        })
    }

    /// Convert the single oldest queued DPB picture into the output ring and invoke `cb`.
    /// Returns `1` if a frame was emitted, `0` if the ready queue was empty, or `-1` on error.
    ///
    /// # Safety
    /// `h` comes from `nsc_vk_open`; `cb` is invoked synchronously.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn nsc_vk_convert_next(
        h: *mut c_void,
        cb: FrameCb,
        user: *mut c_void,
    ) -> c_int {
        with_vk(h, |handle| {
            let emitted = handle.dec.convert_next(|frame| {
                // SAFETY: `frame` is valid for the duration of the synchronous callback.
                unsafe { cb(user, frame) };
            })?;
            handle.err.clear();
            Ok(c_int::from(emitted))
        })
    }

    /// Drop the single oldest queued DPB picture without GPU copy, compute, or output ring
    /// allocation, releasing its DPB / `AuxDst` display lease immediately (used for `fps`
    /// capping and late-frame drops). Returns `1` if a picture was dropped, `0` if the ready
    /// queue was empty, or `-1` on invalid handle, poisoned pipeline, or error.
    ///
    /// # Safety
    /// `h` comes from `nsc_vk_open`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn nsc_vk_drop_ready(h: *mut c_void) -> c_int {
        with_vk(h, |handle| {
            let dropped = handle.dec.drop_next()?;
            handle.err.clear();
            Ok(c_int::from(dropped))
        })
    }

    /// Drain evicted DMA-BUF `buffer_id`s whose backing images were destroyed, trimmed, or
    /// resized. Returns the number of IDs written to `out_ids` (at most `cap`); any overflow
    /// remains buffered for the next call.
    ///
    /// # Safety
    /// `h` comes from `nsc_vk_open`; when `cap > 0`, `out_ids` points to `cap` writable `u64`s.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn nsc_vk_take_evicted(
        h: *mut c_void,
        out_ids: *mut u64,
        cap: usize,
    ) -> usize {
        guard(0, || {
            // SAFETY: `h` comes from `nsc_vk_open` and has not been closed yet.
            let Some(handle) = (unsafe { h.cast::<VkHandle>().as_mut() }) else {
                return 0;
            };
            handle.pending_evicted.extend(handle.dec.take_evicted());
            // SAFETY: caller contract guarantees `out_ids` has capacity `cap`.
            unsafe { drain_evicted(&mut handle.pending_evicted, out_ids, cap) }
        })
    }

    /// Flush buffered reorder pictures at end-of-stream.
    ///
    /// # Safety
    /// Same as `nsc_vk_decode`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn nsc_vk_flush(h: *mut c_void, cb: FrameCb, user: *mut c_void) -> c_int {
        with_vk(h, |handle| {
            handle.dec.flush(|frame| {
                // SAFETY: `frame` is valid for the duration of the synchronous callback.
                unsafe { cb(user, frame) };
            })?;
            handle.err.clear();
            Ok(0)
        })
    }

    /// Reset DPB and reorder queues for a seek or loop wrap.
    ///
    /// # Safety
    /// `h` comes from `nsc_vk_open`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn nsc_vk_reset(h: *mut c_void) -> c_int {
        with_vk(h, |handle| {
            handle.dec.reset()?;
            handle.err.clear();
            Ok(0)
        })
    }

    /// Enable (`on != 0`) or disable (`on == 0`, e.g. `nsc_refuse_video_memory`) DMA-BUF export.
    ///
    /// # Safety
    /// `h` comes from `nsc_vk_open`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn nsc_vk_export(h: *mut c_void, on: u8) -> c_int {
        with_vk(h, |handle| {
            handle.dec.set_export_dmabuf(on != 0)?;
            handle.err.clear();
            Ok(0)
        })
    }

    /// Set the target display size in pixels (`0` = no downscale).
    ///
    /// # Safety
    /// `h` comes from `nsc_vk_open`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn nsc_vk_set_target(h: *mut c_void, width: u32, height: u32) {
        with_vk(h, |handle| {
            handle.dec.set_target(width, height);
            Ok(0)
        });
    }

    /// Return a compositor-held DMA-BUF release token to the output ring.
    ///
    /// # Safety
    /// `h` comes from `nsc_vk_open`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn nsc_vk_release(h: *mut c_void, token: u64) {
        with_vk(h, |handle| {
            handle.dec.release(token);
            Ok(0)
        });
    }

    /// Soft idle trim (400 ms `IDLE_AFTER` / cold-open): releases idle output ring buffers
    /// and staging while preserving held DMA-BUFs and active DPB state for mid-GOP resume.
    /// Full `vkDestroyDevice` + `vkDestroyInstance` (0 MiB VRAM) runs in `nsc_vk_close`.
    ///
    /// # Safety
    /// `h` comes from `nsc_vk_open`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn nsc_vk_idle(h: *mut c_void) {
        with_vk(h, |handle| {
            handle.dec.idle(false);
            Ok(0)
        });
    }

    /// Whether frames currently stay in video memory, and if not, why (`buf` as C string).
    ///
    /// # Safety
    /// `h` comes from `nsc_vk_open`; `buf` is `len` bytes or NULL.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn nsc_vk_note(h: *mut c_void, buf: *mut c_char, len: usize) -> bool {
        guard(false, || {
            // SAFETY: see the contract.
            if let Some(handle) = unsafe { h.cast::<VkHandle>().as_ref() } {
                let (on, why) = handle.dec.in_video_memory();
                write_err(buf, len, why);
                return on;
            }
            false
        })
    }

    /// Text of the last error. Returns its length without the NUL terminator.
    ///
    /// # Safety
    /// `h` comes from `nsc_vk_open`; `buf` is `len` bytes or NULL.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn nsc_vk_error(h: *mut c_void, buf: *mut c_char, len: usize) -> usize {
        guard(0, || {
            // SAFETY: see the contract.
            if let Some(handle) = unsafe { h.cast::<VkHandle>().as_ref() } {
                let msg = if !handle.err.is_empty() {
                    handle.err.as_str()
                } else {
                    handle.dec.last_error()
                };
                write_err(buf, len, msg);
                return msg.len();
            }
            0
        })
    }

    /// Current live `VkDeviceMemory` allocation in bytes.
    ///
    /// # Safety
    /// `h` comes from `nsc_vk_open`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn nsc_vk_vram_bytes(h: *mut c_void) -> u64 {
        guard(0, || {
            // SAFETY: see the contract.
            if let Some(handle) = unsafe { h.cast::<VkHandle>().as_ref() } {
                return handle.dec.vram_bytes();
            }
            0
        })
    }

    /// Destroy the Vulkan Video decoder (`VkVideoSessionKHR`, DPB, output ring, `VkDevice`,
    /// and `VkInstance` -> 0 MiB VRAM).
    ///
    /// # Safety
    /// `h` comes from `nsc_vk_open` and is closed exactly once.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn nsc_vk_close(h: *mut c_void) {
        guard((), || {
            if !h.is_null() {
                // SAFETY: the Box allocated by `nsc_vk_open`.
                drop(unsafe { Box::from_raw(h.cast::<VkHandle>()) });
            }
        });
    }
}

#[cfg(all(feature = "vulkan", target_os = "linux"))]
pub use vk_ffi::*;

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    #[test]
    fn buffer_ids_are_monotonic_and_nonzero() {
        let a = next_buffer_id();
        let b = next_buffer_id();
        let c = next_buffer_id();
        assert!(a >= 1);
        assert_eq!(b, a + 1);
        assert_eq!(c, b + 1);
    }

    #[test]
    fn abi_exports_match_constant() {
        assert_eq!(nsc_gpu_abi(), NSC_GPU_ABI_VERSION);
        assert_eq!(nsc_vaapi_abi(), NSC_GPU_ABI_VERSION);
        assert_eq!(NSC_GPU_ABI, 7);
    }

    #[test]
    fn write_err_truncates_on_utf8_char_boundary() {
        let msg = "ошибка: über 🎬";
        for cap in 1..=msg.len() + 2 {
            let mut buf = vec![0x55 as c_char; cap];
            write_err(buf.as_mut_ptr(), cap, msg);
            let s = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_str().unwrap();
            assert!(msg.starts_with(s), "cap={cap}: got {s:?}");
            assert!(s.len() < cap);
        }
        // NULL and zero-length buffers are harmless no-ops.
        write_err(std::ptr::null_mut(), 16, msg);
        let mut tiny = [0x42 as c_char; 1];
        write_err(tiny.as_mut_ptr(), 0, msg);
        assert_eq!(tiny[0], 0x42);
    }

    #[test]
    fn drain_evicted_handles_overflow_and_null() {
        let mut buf = vec![10, 20, 30, 40];
        assert_eq!(
            unsafe { drain_evicted(&mut buf, std::ptr::null_mut(), 4) },
            0
        );
        assert_eq!(buf, vec![10, 20, 30, 40]);

        let mut out = [0u64; 2];
        assert_eq!(unsafe { drain_evicted(&mut buf, out.as_mut_ptr(), 0) }, 0);
        assert_eq!(buf.len(), 4);

        assert_eq!(unsafe { drain_evicted(&mut buf, out.as_mut_ptr(), 2) }, 2);
        assert_eq!(out, [10, 20]);
        assert_eq!(buf, vec![30, 40]);

        assert_eq!(unsafe { drain_evicted(&mut buf, out.as_mut_ptr(), 2) }, 2);
        assert_eq!(out, [30, 40]);
        assert!(buf.is_empty());

        assert_eq!(unsafe { drain_evicted(&mut buf, out.as_mut_ptr(), 2) }, 0);
    }

    #[cfg(all(feature = "vulkan", target_os = "linux"))]
    #[test]
    fn vk_drop_ready_rejects_null_handle() {
        assert_eq!(unsafe { nsc_vk_drop_ready(std::ptr::null_mut()) }, -1);
    }
}
