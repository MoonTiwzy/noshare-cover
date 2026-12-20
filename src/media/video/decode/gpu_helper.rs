//! Shared loader and ABI v7 frame bridge for `gpu-helper.so` (Vulkan Video + VA-API).
//!
//! Both GPU helper backends share one embedded `.so` loaded via a single `memfd_create` +
//! `dlopen` and unloaded automatically when the last decoder drops its `Arc<GpuHelper>`.

use std::collections::VecDeque;
use std::ffi::{c_char, c_int, c_void};
use std::os::fd::{FromRawFd, OwnedFd};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

#[cfg(any(nsc_gpu_incbin, nsc_gpu_embedded))]
use crate::dl::OwnedLibrary;
use crate::frame::{ColorMatrix, DmaBufFrame, DmaBufPlane, FrameData};
use crate::media::video::pipeline::DecodedFrame;
use crate::media::video::yuv::{Chroma, ChromaPlanes, Converter, Matrix, Plane, YuvImage};

/// Must match `gpu-helper/src/lib.rs::NSC_GPU_ABI_VERSION`.
pub const NSC_GPU_ABI_VERSION: u32 = 7;

/// Alias for [`NSC_GPU_ABI_VERSION`].
#[allow(dead_code)]
pub const NSC_GPU_ABI: u32 = NSC_GPU_ABI_VERSION;

/// Frame payload kind (`NscGpuFrame::kind`).
pub const NSC_KIND_DMABUF: u32 = 1;
pub const NSC_KIND_BGRA: u32 = 2;
pub const NSC_KIND_NV12: u32 = 3;
pub const NSC_KIND_P010: u32 = 4;
pub const NSC_KIND_OPAQUE_FD: u32 = 5;

/// Colour matrix tag (`NscGpuFrame::color_matrix`), matching `nsc_frame::color_matrix`.
pub const NSC_MATRIX_BT601: u8 = 0;
pub const NSC_MATRIX_BT709: u8 = 1;
pub const NSC_MATRIX_BT2020: u8 = 2;
pub const NSC_MATRIX_UNKNOWN: u8 = 0xFF;

/// Colour range tag (`NscGpuFrame::color_range`), matching `nsc_frame::color_range`.
#[allow(dead_code)]
pub const NSC_RANGE_LIMITED: u8 = 0;
#[allow(dead_code)]
pub const NSC_RANGE_FULL: u8 = 1;

#[cfg(nsc_gpu_incbin)]
fn helper_bytes() -> Result<&'static [u8], String> {
    unsafe extern "C" {
        static nsc_gpu_helper_start: u8;
        static nsc_gpu_helper_end: u8;
    }
    let start = &raw const nsc_gpu_helper_start;
    let end = &raw const nsc_gpu_helper_end;
    let len = (end as usize).saturating_sub(start as usize);
    if len == 0 {
        return Err("embedded GPU helper is empty".into());
    }
    // SAFETY: `.rodata.nsc_gpu_helper` linked from `build/gpu_helper_embed.S` spans
    // `[nsc_gpu_helper_start, nsc_gpu_helper_end)` for `'static`.
    Ok(unsafe { std::slice::from_raw_parts(start, len) })
}

#[cfg(all(not(nsc_gpu_incbin), nsc_gpu_embedded))]
static HELPER_SO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gpu-helper.so"));

#[cfg(all(not(nsc_gpu_incbin), nsc_gpu_embedded))]
fn helper_bytes() -> Result<&'static [u8], String> {
    if HELPER_SO.is_empty() {
        return Err("embedded GPU helper is empty".into());
    }
    Ok(HELPER_SO)
}

/// Unified ABI v7 frame layout; must match `gpu-helper/src/lib.rs::NscGpuFrame` byte for byte.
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

pub type FrameCb = unsafe extern "C" fn(*mut c_void, *const NscGpuFrame);

#[cfg(feature = "vaapi")]
#[derive(Clone, Copy)]
pub struct VaapiFns {
    pub open: unsafe extern "C" fn(*const c_char, u32, *mut c_char, usize) -> *mut c_void,
    pub decode:
        unsafe extern "C" fn(*mut c_void, *const u8, usize, i64, FrameCb, *mut c_void) -> c_int,
    pub flush: unsafe extern "C" fn(*mut c_void, FrameCb, *mut c_void) -> c_int,
    pub reset: unsafe extern "C" fn(*mut c_void),
    pub export: unsafe extern "C" fn(*mut c_void, bool) -> c_int,
    pub set_target: unsafe extern "C" fn(*mut c_void, u32, u32),
    pub release: unsafe extern "C" fn(*mut c_void, u64),
    pub idle: unsafe extern "C" fn(*mut c_void),
    pub take_evicted: unsafe extern "C" fn(*mut c_void, *mut u64, usize) -> usize,
    pub note: unsafe extern "C" fn(*mut c_void, *mut c_char, usize) -> bool,
    #[allow(dead_code)] // tests read pictures back
    pub read: unsafe extern "C" fn(*mut c_void, u64, *mut u8, usize) -> c_int,
    pub error: unsafe extern "C" fn(*mut c_void, *mut c_char, usize) -> usize,
    pub close: unsafe extern "C" fn(*mut c_void),
}

#[cfg(feature = "vulkan")]
#[derive(Clone, Copy)]
pub struct VulkanFns {
    pub open: unsafe extern "C" fn(
        u64,
        *const c_char,
        u32,
        u32,
        u32,
        u8,
        *const u64,
        usize,
        *const u8,
        *const u8,
        usize,
        *mut c_char,
        usize,
    ) -> *mut c_void,
    pub decode:
        unsafe extern "C" fn(*mut c_void, *const u8, usize, i64, FrameCb, *mut c_void) -> c_int,
    pub next_ready_pts: unsafe extern "C" fn(*mut c_void, *mut i64) -> c_int,
    pub convert_next: unsafe extern "C" fn(*mut c_void, FrameCb, *mut c_void) -> c_int,
    pub drop_ready: Option<unsafe extern "C" fn(*mut c_void) -> c_int>,
    pub flush: unsafe extern "C" fn(*mut c_void, FrameCb, *mut c_void) -> c_int,
    pub reset: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub export: unsafe extern "C" fn(*mut c_void, u8) -> c_int,
    pub set_target: unsafe extern "C" fn(*mut c_void, u32, u32),
    pub release: unsafe extern "C" fn(*mut c_void, u64),
    pub idle: unsafe extern "C" fn(*mut c_void),
    pub take_evicted: unsafe extern "C" fn(*mut c_void, *mut u64, usize) -> usize,
    pub note: unsafe extern "C" fn(*mut c_void, *mut c_char, usize) -> bool,
    pub error: unsafe extern "C" fn(*mut c_void, *mut c_char, usize) -> usize,
    #[allow(dead_code)]
    pub vram_bytes: unsafe extern "C" fn(*mut c_void) -> u64,
    pub close: unsafe extern "C" fn(*mut c_void),
}

pub struct GpuHelper {
    #[cfg(feature = "vaapi")]
    vaapi: Option<VaapiFns>,
    #[cfg(feature = "vulkan")]
    vulkan: Option<VulkanFns>,
    epoch: u64,
    #[cfg(any(nsc_gpu_incbin, nsc_gpu_embedded))]
    _lib: OwnedLibrary,
}

impl GpuHelper {
    #[cfg(feature = "vaapi")]
    pub fn vaapi(&self) -> Result<VaapiFns, String> {
        self.vaapi
            .ok_or_else(|| "GPU helper built without VA-API".to_string())
    }

    #[cfg(feature = "vulkan")]
    pub fn vulkan(&self) -> Result<VulkanFns, String> {
        self.vulkan
            .ok_or_else(|| "GPU helper built without Vulkan Video".to_string())
    }

    /// Load epoch associated with this `dlopen` instance of `gpu-helper.so`.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Mix this helper's load epoch into a raw helper `buffer_id`, matching [`DmaBufFrame::buffer`].
    pub fn remap_buffer_id(&self, raw_id: u64) -> u64 {
        remap_buffer_id(self.epoch, raw_id)
    }
}

/// One shared helper library, alive while at least one GPU decoder (Vulkan or VA-API) is open.
static HELPER: Mutex<Weak<GpuHelper>> = Mutex::new(Weak::new());

/// Process-wide monotonic load epoch incremented on every fresh `dlopen` of `gpu-helper.so`.
/// Mixed into every non-zero DMA-BUF `buffer_id` so reloading the helper after `dlclose`
/// (which resets the helper's internal `NEXT_BUFFER_ID` to `1`) never aliases a cached
/// `EGLImage` texture in `shim/paint.cpp`.
static LOAD_EPOCH: AtomicU64 = AtomicU64::new(0);

pub fn helper() -> Result<Arc<GpuHelper>, String> {
    let mut slot = HELPER.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(h) = slot.upgrade() {
        return Ok(h);
    }
    let mut h = load()?;
    h.epoch = LOAD_EPOCH.fetch_add(1, Ordering::AcqRel) + 1;
    let h = Arc::new(h);
    *slot = Arc::downgrade(&h);
    Ok(h)
}

#[cfg(not(any(nsc_gpu_incbin, nsc_gpu_embedded)))]
fn load() -> Result<GpuHelper, String> {
    Err("plugin built without GPU helper (make without gpu-helper)".into())
}

#[cfg(any(nsc_gpu_incbin, nsc_gpu_embedded))]
fn load() -> Result<GpuHelper, String> {
    use std::io::Write;

    let bytes = helper_bytes()?;
    // SAFETY: memfd_create with a valid C string; the fd is immediately owned by File.
    let fd = unsafe { libc::memfd_create(c"noshare-cover-gpu".as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        return Err(format!("memfd_create: {}", std::io::Error::last_os_error()));
    }
    // SAFETY: valid owned fd returned by memfd_create.
    let mut file = unsafe { std::fs::File::from_raw_fd(fd) };
    file.write_all(bytes).map_err(|e| format!("memfd: {e}"))?;
    let path = format!("/proc/self/fd/{fd}");
    // After dlopen the mapping stays alive on its own, so the fd can be closed.
    let lib = OwnedLibrary::open(&path).map_err(|e| format!("failed to load GPU helper: {e}"))?;
    drop(file);

    // SAFETY: signatures match gpu-helper/src/lib.rs; the ABI version is verified first.
    unsafe {
        let abi: unsafe extern "C" fn() -> u32 = lib.sym(c"nsc_gpu_abi")?;
        if abi() != NSC_GPU_ABI_VERSION {
            return Err(format!(
                "GPU helper ABI mismatch (got {}, expected {NSC_GPU_ABI_VERSION})",
                abi()
            ));
        }

        #[cfg(feature = "vaapi")]
        let vaapi = match lib.sym(c"nsc_vaapi_open") {
            Ok(open) => Some(VaapiFns {
                open,
                decode: lib.sym(c"nsc_vaapi_decode")?,
                flush: lib.sym(c"nsc_vaapi_flush")?,
                reset: lib.sym(c"nsc_vaapi_reset")?,
                export: lib.sym(c"nsc_vaapi_export")?,
                set_target: lib.sym(c"nsc_vaapi_set_target")?,
                release: lib.sym(c"nsc_vaapi_release")?,
                idle: lib.sym(c"nsc_vaapi_idle")?,
                take_evicted: lib.sym(c"nsc_vaapi_take_evicted")?,
                note: lib.sym(c"nsc_vaapi_note")?,
                read: lib.sym(c"nsc_vaapi_read")?,
                error: lib.sym(c"nsc_vaapi_error")?,
                close: lib.sym(c"nsc_vaapi_close")?,
            }),
            Err(_) => None,
        };

        #[cfg(feature = "vulkan")]
        let vulkan = match lib.sym(c"nsc_vk_open") {
            Ok(open) => Some(VulkanFns {
                open,
                decode: lib.sym(c"nsc_vk_decode")?,
                next_ready_pts: lib.sym(c"nsc_vk_next_ready_pts")?,
                convert_next: lib.sym(c"nsc_vk_convert_next")?,
                drop_ready: lib.sym(c"nsc_vk_drop_ready").ok(),
                flush: lib.sym(c"nsc_vk_flush")?,
                reset: lib.sym(c"nsc_vk_reset")?,
                export: lib.sym(c"nsc_vk_export")?,
                set_target: lib.sym(c"nsc_vk_set_target")?,
                release: lib.sym(c"nsc_vk_release")?,
                idle: lib.sym(c"nsc_vk_idle")?,
                take_evicted: lib.sym(c"nsc_vk_take_evicted")?,
                note: lib.sym(c"nsc_vk_note")?,
                error: lib.sym(c"nsc_vk_error")?,
                vram_bytes: lib.sym(c"nsc_vk_vram_bytes")?,
                close: lib.sym(c"nsc_vk_close")?,
            }),
            Err(_) => None,
        };

        Ok(GpuHelper {
            #[cfg(feature = "vaapi")]
            vaapi,
            #[cfg(feature = "vulkan")]
            vulkan,
            epoch: 0,
            _lib: lib,
        })
    }
}

/// Tokens of DMA-BUF frames nobody shows any more, queued for return to the helper on the
/// decoder thread.
pub type Released = Arc<Mutex<Vec<u64>>>;

/// Synchronous callback target shared by `VaapiDecoder` and `VulkanDecoder`.
pub struct Sink<'a> {
    pub frames: &'a mut VecDeque<DecodedFrame>,
    pub conv: &'a mut Converter,
    pub released: &'a Released,
    pub epoch: u64,
}

fn decode_matrix(code: u8, height: u32) -> Matrix {
    match code {
        NSC_MATRIX_BT601 => Matrix::Bt601,
        NSC_MATRIX_BT709 => Matrix::Bt709,
        NSC_MATRIX_BT2020 => Matrix::Bt2020,
        _ => Matrix::guess(height),
    }
}

fn dmabuf_color_matrix(code: u8, height: u32) -> u8 {
    match code {
        NSC_MATRIX_BT601 => ColorMatrix::Bt601.ffi_code(),
        NSC_MATRIX_BT709 => ColorMatrix::Bt709.ffi_code(),
        NSC_MATRIX_BT2020 => ColorMatrix::Bt2020.ffi_code(),
        _ => ColorMatrix::guess(height).ffi_code(),
    }
}

fn pts_from_us(pts_us: i64) -> Duration {
    Duration::from_micros(u64::try_from(pts_us).unwrap_or(0))
}

#[inline]
fn remap_buffer_id(epoch: u64, raw_id: u64) -> u64 {
    if raw_id == 0 {
        return 0;
    }
    ((epoch & 0xFFFF_FFFF) << 32) | (raw_id & 0xFFFF_FFFF)
}

fn dmabuf_frame(
    f: &NscGpuFrame,
    released: &Released,
    epoch: u64,
    is_opaque_fd: bool,
) -> Option<DecodedFrame> {
    let token = f.token;
    let back = Arc::clone(released);
    let release = move || {
        if token != 0 {
            back.lock().unwrap_or_else(|e| e.into_inner()).push(token);
        }
    };
    let n = f.num_planes as usize;
    if !(1..=4).contains(&n) || (is_opaque_fd && n != 2) {
        release();
        return None;
    }
    let mut planes = Vec::with_capacity(n);
    for i in 0..n {
        let src_fd = f.fds[i];
        if src_fd < 0 {
            release();
            return None;
        }
        // SAFETY: `src_fd` is valid for the duration of the synchronous callback.
        let dup = unsafe { libc::fcntl(src_fd, libc::F_DUPFD_CLOEXEC, 0) };
        if dup < 0 {
            release();
            return None;
        }
        planes.push(DmaBufPlane {
            // SAFETY: freshly duplicated fd owned by `OwnedFd`.
            fd: unsafe { OwnedFd::from_raw_fd(dup) },
            offset: f.offsets[i],
            stride: f.strides[i],
        });
    }
    Some(DecodedFrame {
        pts: pts_from_us(f.pts_us),
        data: FrameData::DmaBuf(Arc::new(DmaBufFrame {
            width: f.width,
            height: f.height,
            fourcc: f.fourcc,
            modifier: f.modifier,
            planes,
            buffer: remap_buffer_id(epoch, f.buffer_id),
            color_matrix: dmabuf_color_matrix(f.color_matrix, f.height),
            color_range: u8::from(f.color_range != 0),
            is_opaque_fd,
            release: Some(Box::new(release)),
        })),
    })
}

fn bgra_frame(f: &NscGpuFrame, conv: &mut Converter) -> Option<DecodedFrame> {
    if f.plane0.is_null() {
        return None;
    }
    let (w, h) = (f.width as usize, f.height as usize);
    let row_bytes = w.checked_mul(4)?;
    let stride = f.strides[0] as usize;
    if stride < row_bytes {
        return None;
    }
    let src_len = stride.checked_mul(h - 1)?.checked_add(row_bytes)?;
    // SAFETY: helper guarantees `stride * (h - 1) + w * 4` valid bytes during the callback.
    let src = unsafe { std::slice::from_raw_parts(f.plane0, src_len) };
    let cpu = conv.copy_bgra(f.width, f.height, src, stride)?;
    Some(DecodedFrame {
        pts: pts_from_us(f.pts_us),
        data: FrameData::Cpu(cpu),
    })
}

fn yuv_semiplanar_frame(f: &NscGpuFrame, conv: &mut Converter, bpp: usize) -> Option<DecodedFrame> {
    if f.plane0.is_null() || f.plane1.is_null() {
        return None;
    }
    let (w, h) = (f.width as usize, f.height as usize);
    let y_stride = f.strides[0] as usize;
    let uv_stride = f.strides[1] as usize;
    let y_row = w.checked_mul(bpp)?;
    let uv_row = w.div_ceil(2).checked_mul(2)?.checked_mul(bpp)?;
    if y_stride < y_row || uv_stride < uv_row {
        return None;
    }
    let ch = h.div_ceil(2);
    let y_len = y_stride.checked_mul(h - 1)?.checked_add(y_row)?;
    let uv_len = uv_stride.checked_mul(ch - 1)?.checked_add(uv_row)?;
    // SAFETY: helper guarantees the plane slices are valid for the duration of the callback.
    let y = unsafe { std::slice::from_raw_parts(f.plane0, y_len) };
    let uv = unsafe { std::slice::from_raw_parts(f.plane1, uv_len) };
    let img = YuvImage {
        width: f.width,
        height: f.height,
        // P010 stores 10-bit samples MSB-aligned in u16 words (same as P016 in yuv.rs).
        bit_depth: if bpp == 2 { 16 } else { 8 },
        chroma: Chroma::Sub420,
        matrix: decode_matrix(f.color_matrix, f.height),
        full_range: f.color_range != 0,
        y: Plane {
            data: y,
            stride: y_stride,
        },
        uv: ChromaPlanes::Interleaved(Plane {
            data: uv,
            stride: uv_stride,
        }),
    };
    let cpu = conv.convert(&img)?;
    Some(DecodedFrame {
        pts: pts_from_us(f.pts_us),
        data: FrameData::Cpu(cpu),
    })
}

/// Shared ABI v7 frame callback for both VA-API and Vulkan Video decoders.
///
/// # Safety
/// `user` must point to a valid [`Sink`] for the duration of the call, and `f` must point to
/// an initialized [`NscGpuFrame`] whose borrowed plane pointers and fds remain valid until
/// this callback returns.
pub unsafe extern "C" fn on_gpu_frame(user: *mut c_void, f: *const NscGpuFrame) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: `user` is our `Sink`; `f` is valid for the synchronous callback duration.
        let (Some(sink), Some(f)) = (unsafe { user.cast::<Sink<'_>>().as_mut() }, unsafe {
            f.as_ref()
        }) else {
            return;
        };
        if f.width == 0 || f.height == 0 {
            if matches!(f.kind, NSC_KIND_DMABUF | NSC_KIND_OPAQUE_FD) && f.token != 0 {
                sink.released
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(f.token);
            }
            return;
        }
        let decoded = match f.kind {
            NSC_KIND_DMABUF => dmabuf_frame(f, sink.released, sink.epoch, false),
            NSC_KIND_OPAQUE_FD => dmabuf_frame(f, sink.released, sink.epoch, true),
            NSC_KIND_BGRA => bgra_frame(f, sink.conv),
            NSC_KIND_NV12 => yuv_semiplanar_frame(f, sink.conv, 1),
            NSC_KIND_P010 => yuv_semiplanar_frame(f, sink.conv, 2),
            _ => None,
        };
        if let Some(frame) = decoded {
            sink.frames.push_back(frame);
        }
    }));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_frame() -> NscGpuFrame {
        NscGpuFrame {
            pts_us: 0,
            modifier: 0,
            token: 0,
            buffer_id: 0,
            plane0: std::ptr::null(),
            plane1: std::ptr::null(),
            width: 0,
            height: 0,
            kind: 0,
            fourcc: 0,
            num_planes: 0,
            fds: [-1; 4],
            offsets: [0; 4],
            strides: [0; 4],
            color_matrix: NSC_MATRIX_UNKNOWN,
            color_range: NSC_RANGE_LIMITED,
            _pad: [0; 2],
        }
    }

    fn run_cb(f: &NscGpuFrame) -> (VecDeque<DecodedFrame>, Vec<u64>) {
        let (mut conv, released) = (Converter::default(), Released::default());
        let mut frames = VecDeque::new();
        let mut sink = Sink {
            frames: &mut frames,
            conv: &mut conv,
            released: &released,
            epoch: 1,
        };
        // SAFETY: `sink` and `f` outlive the callback.
        unsafe { on_gpu_frame((&raw mut sink).cast(), f) };
        let returned = released.lock().unwrap().clone();
        (frames, returned)
    }

    #[test]
    fn bgra_contiguous_and_padded_stride_copy_verbatim() {
        let src: Vec<u8> = vec![
            10, 20, 30, 255, 40, 50, 60, 255, // row 0 (2 px)
            70, 80, 90, 255, 100, 110, 120, 255, // row 1 (2 px)
        ];
        let mut f = empty_frame();
        f.pts_us = 16_666;
        f.width = 2;
        f.height = 2;
        f.kind = NSC_KIND_BGRA;
        f.plane0 = src.as_ptr();
        f.strides[0] = 8;
        let (mut frames, _) = run_cb(&f);
        assert_eq!(frames.len(), 1);
        let df = frames.pop_front().unwrap();
        assert_eq!(df.pts, Duration::from_micros(16_666));
        let FrameData::Cpu(cpu) = df.data else {
            panic!("expected CPU frame");
        };
        assert_eq!((cpu.width, cpu.height, cpu.stride), (2, 2, 8));
        assert!(cpu.is_opaque());
        assert_eq!(&*cpu.pixels, &src[..]);

        // Padded row stride (12 bytes per row for 2px wide = 8 bytes data + 4 bytes padding)
        let padded: Vec<u8> = vec![
            10, 20, 30, 255, 40, 50, 60, 255, 0xAA, 0xBB, 0xCC, 0xDD, // row 0 + pad
            70, 80, 90, 255, 100, 110, 120, 255, // row 1 (exact end)
        ];
        f.plane0 = padded.as_ptr();
        f.strides[0] = 12;
        let (mut frames, _) = run_cb(&f);
        let FrameData::Cpu(cpu) = frames.pop_front().unwrap().data else {
            panic!("expected CPU frame");
        };
        assert_eq!(&*cpu.pixels, &src[..]);
    }

    #[test]
    fn p010_msb_aligned_converts_like_nv12() {
        let (w, h) = (4usize, 4usize);
        let (y8, u8v, v8v) = (120u8, 100u8, 180u8);

        // NV12 reference
        let ys8 = vec![y8; w * h];
        let uvs8: Vec<u8> = [u8v, v8v].into_iter().cycle().take(w * (h / 2)).collect();
        let mut f8 = empty_frame();
        f8.width = w as u32;
        f8.height = h as u32;
        f8.kind = NSC_KIND_NV12;
        f8.plane0 = ys8.as_ptr();
        f8.plane1 = uvs8.as_ptr();
        f8.strides[0] = w as u32;
        f8.strides[1] = w as u32;
        f8.color_matrix = NSC_MATRIX_BT709;
        let FrameData::Cpu(cpu8) = run_cb(&f8).0.pop_front().unwrap().data else {
            panic!("expected CPU frame");
        };

        // P010 equivalent: 8-bit sample placed in top 8 bits of each u16 LE word
        let ys16: Vec<u8> = (0..w * h)
            .flat_map(|_| (u16::from(y8) << 8).to_le_bytes())
            .collect();
        let uvs16: Vec<u8> = (0..(w / 2) * (h / 2))
            .flat_map(|_| {
                let u = (u16::from(u8v) << 8).to_le_bytes();
                let v = (u16::from(v8v) << 8).to_le_bytes();
                [u[0], u[1], v[0], v[1]]
            })
            .collect();
        let mut f10 = empty_frame();
        f10.width = w as u32;
        f10.height = h as u32;
        f10.kind = NSC_KIND_P010;
        f10.plane0 = ys16.as_ptr();
        f10.plane1 = uvs16.as_ptr();
        f10.strides[0] = (w * 2) as u32;
        f10.strides[1] = (w * 2) as u32;
        f10.color_matrix = NSC_MATRIX_BT709;
        let FrameData::Cpu(cpu10) = run_cb(&f10).0.pop_front().unwrap().data else {
            panic!("expected CPU frame");
        };
        assert_eq!(&*cpu10.pixels, &*cpu8.pixels);
    }

    #[test]
    fn bad_dmabuf_and_zero_dim_return_token_immediately() {
        let mut f = empty_frame();
        f.width = 16;
        f.height = 16;
        f.kind = NSC_KIND_DMABUF;
        f.num_planes = 1;
        f.fds[0] = -1;
        f.token = 42;
        let (frames, returned) = run_cb(&f);
        assert!(frames.is_empty());
        assert_eq!(returned, vec![42]);

        let mut z = empty_frame();
        z.width = 0;
        z.height = 16;
        z.kind = NSC_KIND_DMABUF;
        z.token = 99;
        let (frames, returned) = run_cb(&z);
        assert!(frames.is_empty());
        assert_eq!(returned, vec![99]);
    }

    #[test]
    fn two_plane_nv12_dmabuf_preserves_planes_and_color_metadata() {
        use std::os::fd::AsRawFd;

        // SAFETY: memfd_create with valid name; immediately owned by OwnedFd.
        let fd0 = unsafe {
            let raw = libc::memfd_create(c"nsc-test-p0".as_ptr(), libc::MFD_CLOEXEC);
            assert!(raw >= 0);
            OwnedFd::from_raw_fd(raw)
        };
        let fd1 = unsafe {
            let raw = libc::memfd_create(c"nsc-test-p1".as_ptr(), libc::MFD_CLOEXEC);
            assert!(raw >= 0);
            OwnedFd::from_raw_fd(raw)
        };

        let mut f = empty_frame();
        f.pts_us = 33_333;
        f.width = 1920;
        f.height = 1080;
        f.kind = NSC_KIND_DMABUF;
        f.fourcc = crate::frame::DRM_FORMAT_NV12;
        f.modifier = 0x0300_0000_0000_0010;
        f.token = 77;
        f.buffer_id = 5;
        f.num_planes = 2;
        f.fds = [fd0.as_raw_fd(), fd1.as_raw_fd(), -1, -1];
        f.offsets = [0, 1920 * 1088, 0, 0];
        f.strides = [1920, 1920, 0, 0];
        f.color_matrix = NSC_MATRIX_BT2020;
        f.color_range = NSC_RANGE_FULL;

        let (mut conv, released) = (Converter::default(), Released::default());
        let mut frames = VecDeque::new();
        let mut sink = Sink {
            frames: &mut frames,
            conv: &mut conv,
            released: &released,
            epoch: 3,
        };
        // SAFETY: `sink` and `f` outlive the callback.
        unsafe { on_gpu_frame((&raw mut sink).cast(), &f) };
        assert_eq!(frames.len(), 1);
        assert!(released.lock().unwrap().is_empty());

        let df = frames.pop_front().unwrap();
        let FrameData::DmaBuf(dma) = df.data else {
            panic!("expected DmaBuf frame");
        };
        assert_eq!(dma.fourcc, crate::frame::DRM_FORMAT_NV12);
        assert!(!dma.is_opaque_fd);
        assert_eq!(dma.planes.len(), 2);
        assert_eq!(dma.planes[1].offset, 1920 * 1088);
        assert_eq!(dma.buffer, (3u64 << 32) | 5);
        assert_eq!(dma.color_matrix, 2); // BT.2020
        assert_eq!(dma.color_range, 1); // full range

        drop(dma);
        assert_eq!(*released.lock().unwrap(), vec![77]);

        // Unknown matrix falls back by height: >= 720 -> BT.709 (1), < 720 -> BT.601 (0).
        assert_eq!(dmabuf_color_matrix(NSC_MATRIX_UNKNOWN, 1080), 1);
        assert_eq!(dmabuf_color_matrix(NSC_MATRIX_UNKNOWN, 480), 0);
    }

    #[test]
    fn opaque_fd_nv12_preserves_alloc_sizes_dedicated_and_releases_token() {
        use std::os::fd::AsRawFd;

        // SAFETY: memfd_create with valid name; immediately owned by OwnedFd.
        let fd0 = unsafe {
            let raw = libc::memfd_create(c"nsc-test-op0".as_ptr(), libc::MFD_CLOEXEC);
            assert!(raw >= 0);
            OwnedFd::from_raw_fd(raw)
        };
        let fd1 = unsafe {
            let raw = libc::memfd_create(c"nsc-test-op1".as_ptr(), libc::MFD_CLOEXEC);
            assert!(raw >= 0);
            OwnedFd::from_raw_fd(raw)
        };

        let mut f = empty_frame();
        f.pts_us = 16_666;
        f.width = 2560;
        f.height = 1440;
        f.kind = NSC_KIND_OPAQUE_FD;
        f.fourcc = crate::frame::DRM_FORMAT_NV12;
        f.modifier = 1; // dedicated = true
        f.token = 88;
        f.buffer_id = 9;
        f.num_planes = 2;
        f.fds = [fd0.as_raw_fd(), fd1.as_raw_fd(), -1, -1];
        f.offsets = [0, 0, 0, 0];
        f.strides = [4_194_304, 2_097_152, 0, 0]; // allocation sizes in bytes
        f.color_matrix = NSC_MATRIX_BT709;
        f.color_range = NSC_RANGE_LIMITED;

        let (mut conv, released) = (Converter::default(), Released::default());
        let mut frames = VecDeque::new();
        let mut sink = Sink {
            frames: &mut frames,
            conv: &mut conv,
            released: &released,
            epoch: 4,
        };
        // SAFETY: `sink` and `f` outlive the callback.
        unsafe { on_gpu_frame((&raw mut sink).cast(), &f) };
        assert_eq!(frames.len(), 1);
        assert!(released.lock().unwrap().is_empty());

        let df = frames.pop_front().unwrap();
        let FrameData::DmaBuf(dma) = df.data else {
            panic!("expected DmaBuf/OpaqueFd frame");
        };
        assert!(dma.is_opaque_fd);
        assert_eq!(dma.fourcc, crate::frame::DRM_FORMAT_NV12);
        assert_eq!(dma.modifier, 1);
        assert_eq!(dma.planes.len(), 2);
        assert_eq!(dma.planes[0].stride, 4_194_304);
        assert_eq!(dma.planes[1].stride, 2_097_152);
        assert_eq!(dma.buffer, (4u64 << 32) | 9);
        assert_eq!(dma.color_matrix, 1);
        assert_eq!(dma.color_range, 0);

        drop(dma);
        assert_eq!(*released.lock().unwrap(), vec![88]);

        // Zero-dim and non-2-plane opaque frames return their token immediately.
        let mut bad = empty_frame();
        bad.width = 0;
        bad.height = 16;
        bad.kind = NSC_KIND_OPAQUE_FD;
        bad.token = 101;
        let (frames, returned) = run_cb(&bad);
        assert!(frames.is_empty());
        assert_eq!(returned, vec![101]);

        bad.width = 16;
        bad.num_planes = 1;
        bad.fds[0] = fd0.as_raw_fd();
        bad.token = 102;
        let (frames, returned) = run_cb(&bad);
        assert!(frames.is_empty());
        assert_eq!(returned, vec![102]);
    }

    #[test]
    fn remap_buffer_id_separates_helper_reload_epochs() {
        assert_eq!(remap_buffer_id(1, 0), 0);
        assert_eq!(remap_buffer_id(2, 0), 0);
        let first_load_id1 = remap_buffer_id(1, 1);
        let first_load_id2 = remap_buffer_id(1, 2);
        let second_load_id1 = remap_buffer_id(2, 1);
        assert_ne!(first_load_id1, 0);
        assert_ne!(first_load_id1, first_load_id2);
        assert_ne!(
            first_load_id1, second_load_id1,
            "reloading gpu-helper.so must never alias prior buffer_id=1"
        );
        assert_eq!(first_load_id1, (1u64 << 32) | 1);
        assert_eq!(second_load_id1, (2u64 << 32) | 1);
    }
}
