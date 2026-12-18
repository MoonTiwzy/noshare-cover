//! Unified GPU decode helper (Vulkan Video + VA-API) for noshare-cover.
//!
//! Loaded once from an embedded memfd via `dlopen`. Both `libvulkan.so.1` and
//! `libva.so.2` / `libva-drm.so.2` are opened lazily via `dlopen` so neither is
//! a hard `DT_NEEDED` dependency.

#![cfg_attr(not(target_os = "linux"), allow(unused))]

use std::ffi::{c_char, c_int, c_void};
use std::sync::atomic::{AtomicU64, Ordering};

/// ABI version shared between `gpu-helper` and the main `noshare-cover` plugin.
pub const NSC_GPU_ABI: u32 = 5;

/// Frame payload kind (`NscGpuFrame::kind`).
pub const NSC_KIND_DMABUF: u32 = 1;
pub const NSC_KIND_BGRA: u32 = 2;
pub const NSC_KIND_NV12: u32 = 3;
pub const NSC_KIND_P010: u32 = 4;

/// Colour matrix tag (`NscGpuFrame::matrix`).
pub const NSC_MATRIX_UNKNOWN: u8 = 0;
pub const NSC_MATRIX_BT601: u8 = 1;
pub const NSC_MATRIX_BT709: u8 = 2;
pub const NSC_MATRIX_BT2020: u8 = 3;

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
/// - `NSC_KIND_BGRA`: premultiplied BGRA8 CPU readback in `plane0` with row pitch `strides[0]`.
/// - `NSC_KIND_NV12`: 8-bit semi-planar Y (`plane0`, `strides[0]`) + interleaved UV (`plane1`, `strides[1]`).
/// - `NSC_KIND_P010`: 10-bit MSB-aligned semi-planar Y (`plane0`, `strides[0]`) + interleaved UV (`plane1`, `strides[1]`).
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
    pub matrix: u8,
    pub full_range: u8,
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
    assert!(std::mem::offset_of!(NscGpuFrame, matrix) == 116);
    assert!(std::mem::offset_of!(NscGpuFrame, full_range) == 117);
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
    NSC_GPU_ABI
}

#[unsafe(no_mangle)]
pub extern "C" fn nsc_vaapi_abi() -> u32 {
    NSC_GPU_ABI
}

pub(crate) fn write_err(buf: *mut c_char, len: usize, msg: &str) {
    if buf.is_null() || len == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(len - 1);
    // SAFETY: the caller provided a buffer of `len` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.cast::<u8>(), n);
        *buf.add(n) = 0;
    }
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

#[cfg(all(feature = "vulkan", target_os = "linux"))]
pub mod vk_sys;

#[cfg(all(feature = "vulkan", target_os = "linux"))]
pub mod vk;

#[cfg(all(feature = "vulkan", target_os = "linux"))]
mod vk_ffi {
    use super::*;
    use std::ffi::CStr;

    struct VkHandle {
        dec: vk::VkDecoder,
        err: String,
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
    /// `node_path` is a NUL-terminated C string or NULL; `err` is `err_len` bytes or NULL.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn nsc_vk_open(
        render_dev: u64,
        node_path: *const c_char,
        codec: u32,
        _width: u32,
        _height: u32,
        export_dmabuf: u8,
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
        match std::panic::catch_unwind(|| {
            vk::VkDecoder::open_with_options(
                kind,
                render_dev,
                node.as_deref(),
                export_dmabuf != 0,
                false,
                None,
            )
        }) {
            Ok(Ok(dec)) => Box::into_raw(Box::new(VkHandle {
                dec,
                err: String::new(),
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

    /// Feed one encoded packet. Returns `0` on success, `1` if the stream profile/extent
    /// is unsupported by Vulkan Video (caller should fall back), or `-1` on fatal error.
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
                    handle.err =
                        "Vulkan Video: unsupported stream profile or resolution".to_owned();
                    Ok(1)
                }
            }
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
        assert_eq!(nsc_gpu_abi(), NSC_GPU_ABI);
        assert_eq!(nsc_vaapi_abi(), NSC_GPU_ABI);
    }
}
