//! Shared loader and ABI v5 frame bridge for `gpu-helper.so` (Vulkan Video + VA-API).
//!
//! Both GPU helper backends share one embedded `.so` loaded via a single `memfd_create` +
//! `dlopen` and unloaded automatically when the last decoder drops its `Arc<GpuHelper>`.

use std::collections::VecDeque;
use std::ffi::{c_char, c_int, c_void};
use std::os::fd::{FromRawFd, OwnedFd};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

#[cfg(nsc_gpu_embedded)]
use libloading::Library;

use crate::frame::{CpuFrame, DmaBufFrame, DmaBufPlane, FrameData};
use crate::media::video::pipeline::DecodedFrame;
use crate::media::video::yuv::{Chroma, ChromaPlanes, Converter, Matrix, Plane, YuvImage};

/// Must match `gpu-helper/src/lib.rs::NSC_GPU_ABI`.
#[cfg(nsc_gpu_embedded)]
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

#[cfg(nsc_gpu_embedded)]
static HELPER_SO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gpu-helper.so"));

/// Unified ABI v5 frame layout; must match `gpu-helper/src/lib.rs::NscGpuFrame` byte for byte.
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

pub type FrameCb = unsafe extern "C" fn(*mut c_void, *const NscGpuFrame);

#[cfg(feature = "vaapi")]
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
    pub note: unsafe extern "C" fn(*mut c_void, *mut c_char, usize) -> bool,
    #[allow(dead_code)] // tests read pictures back
    pub read: unsafe extern "C" fn(*mut c_void, u64, *mut u8, usize) -> c_int,
    pub error: unsafe extern "C" fn(*mut c_void, *mut c_char, usize) -> usize,
    pub close: unsafe extern "C" fn(*mut c_void),
}

#[cfg(feature = "vulkan")]
pub struct VulkanFns {
    pub open: unsafe extern "C" fn(
        u64,
        *const c_char,
        u32,
        u32,
        u32,
        u8,
        *mut c_char,
        usize,
    ) -> *mut c_void,
    pub decode:
        unsafe extern "C" fn(*mut c_void, *const u8, usize, i64, FrameCb, *mut c_void) -> c_int,
    pub flush: unsafe extern "C" fn(*mut c_void, FrameCb, *mut c_void) -> c_int,
    pub reset: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub export: unsafe extern "C" fn(*mut c_void, u8) -> c_int,
    pub set_target: unsafe extern "C" fn(*mut c_void, u32, u32),
    pub release: unsafe extern "C" fn(*mut c_void, u64),
    pub idle: unsafe extern "C" fn(*mut c_void),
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
    #[cfg(nsc_gpu_embedded)]
    _lib: Library,
}

impl GpuHelper {
    #[cfg(feature = "vaapi")]
    pub fn vaapi(&self) -> Result<&VaapiFns, String> {
        self.vaapi
            .as_ref()
            .ok_or_else(|| "GPU helper built without VA-API".to_string())
    }

    #[cfg(feature = "vulkan")]
    pub fn vulkan(&self) -> Result<&VulkanFns, String> {
        self.vulkan
            .as_ref()
            .ok_or_else(|| "GPU helper built without Vulkan Video".to_string())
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
    let h = Arc::new(load()?);
    LOAD_EPOCH.fetch_add(1, Ordering::AcqRel);
    *slot = Arc::downgrade(&h);
    Ok(h)
}

#[cfg(not(nsc_gpu_embedded))]
fn load() -> Result<GpuHelper, String> {
    Err("plugin built without GPU helper (make without gpu-helper)".into())
}

#[cfg(nsc_gpu_embedded)]
fn load() -> Result<GpuHelper, String> {
    use std::io::Write;

    // SAFETY: memfd_create with a valid C string; the fd is immediately owned by File.
    let fd = unsafe { libc::memfd_create(c"noshare-cover-gpu".as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        return Err(format!("memfd_create: {}", std::io::Error::last_os_error()));
    }
    // SAFETY: valid owned fd returned by memfd_create.
    let mut file = unsafe { std::fs::File::from_raw_fd(fd) };
    file.write_all(HELPER_SO)
        .map_err(|e| format!("memfd: {e}"))?;
    let path = format!("/proc/self/fd/{fd}");
    // SAFETY: our own helper; no constructors with side effects.
    // After dlopen the mapping stays alive on its own, so the fd can be closed.
    let lib = unsafe { Library::new(&path) }.map_err(|e| {
        let e = e.to_string();
        if e.contains("libgbm") {
            format!("libgbm not found for GPU helper: {e}")
        } else {
            format!("failed to load GPU helper: {e}")
        }
    })?;
    drop(file);

    // SAFETY: signatures match gpu-helper/src/lib.rs; the ABI version is verified first.
    unsafe {
        let abi: unsafe extern "C" fn() -> u32 =
            *lib.get(b"nsc_gpu_abi\0").map_err(|e| e.to_string())?;
        if abi() != NSC_GPU_ABI {
            return Err(format!(
                "GPU helper ABI mismatch (got {}, expected {NSC_GPU_ABI})",
                abi()
            ));
        }

        #[cfg(feature = "vaapi")]
        let vaapi = match lib.get(b"nsc_vaapi_open\0") {
            Ok(open) => Some(VaapiFns {
                open: *open,
                decode: *lib.get(b"nsc_vaapi_decode\0").map_err(|e| e.to_string())?,
                flush: *lib.get(b"nsc_vaapi_flush\0").map_err(|e| e.to_string())?,
                reset: *lib.get(b"nsc_vaapi_reset\0").map_err(|e| e.to_string())?,
                export: *lib.get(b"nsc_vaapi_export\0").map_err(|e| e.to_string())?,
                set_target: *lib
                    .get(b"nsc_vaapi_set_target\0")
                    .map_err(|e| e.to_string())?,
                release: *lib.get(b"nsc_vaapi_release\0").map_err(|e| e.to_string())?,
                idle: *lib.get(b"nsc_vaapi_idle\0").map_err(|e| e.to_string())?,
                note: *lib.get(b"nsc_vaapi_note\0").map_err(|e| e.to_string())?,
                read: *lib.get(b"nsc_vaapi_read\0").map_err(|e| e.to_string())?,
                error: *lib.get(b"nsc_vaapi_error\0").map_err(|e| e.to_string())?,
                close: *lib.get(b"nsc_vaapi_close\0").map_err(|e| e.to_string())?,
            }),
            Err(_) => None,
        };

        #[cfg(feature = "vulkan")]
        let vulkan = match lib.get(b"nsc_vk_open\0") {
            Ok(open) => Some(VulkanFns {
                open: *open,
                decode: *lib.get(b"nsc_vk_decode\0").map_err(|e| e.to_string())?,
                flush: *lib.get(b"nsc_vk_flush\0").map_err(|e| e.to_string())?,
                reset: *lib.get(b"nsc_vk_reset\0").map_err(|e| e.to_string())?,
                export: *lib.get(b"nsc_vk_export\0").map_err(|e| e.to_string())?,
                set_target: *lib.get(b"nsc_vk_set_target\0").map_err(|e| e.to_string())?,
                release: *lib.get(b"nsc_vk_release\0").map_err(|e| e.to_string())?,
                idle: *lib.get(b"nsc_vk_idle\0").map_err(|e| e.to_string())?,
                note: *lib.get(b"nsc_vk_note\0").map_err(|e| e.to_string())?,
                error: *lib.get(b"nsc_vk_error\0").map_err(|e| e.to_string())?,
                vram_bytes: *lib.get(b"nsc_vk_vram_bytes\0").map_err(|e| e.to_string())?,
                close: *lib.get(b"nsc_vk_close\0").map_err(|e| e.to_string())?,
            }),
            Err(_) => None,
        };

        Ok(GpuHelper {
            #[cfg(feature = "vaapi")]
            vaapi,
            #[cfg(feature = "vulkan")]
            vulkan,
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
}

fn decode_matrix(code: u8, height: u32) -> Matrix {
    match code {
        NSC_MATRIX_BT601 => Matrix::Bt601,
        NSC_MATRIX_BT709 => Matrix::Bt709,
        NSC_MATRIX_BT2020 => Matrix::Bt2020,
        _ => Matrix::guess(height),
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

fn dmabuf_frame(f: &NscGpuFrame, released: &Released) -> Option<DecodedFrame> {
    let token = f.token;
    let back = Arc::clone(released);
    let release = move || {
        if token != 0 {
            back.lock().unwrap_or_else(|e| e.into_inner()).push(token);
        }
    };
    let n = f.num_planes as usize;
    if !(1..=4).contains(&n) {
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
            buffer: remap_buffer_id(LOAD_EPOCH.load(Ordering::Acquire), f.buffer_id),
            release: Some(Box::new(release)),
        })),
    })
}

fn bgra_frame(f: &NscGpuFrame) -> Option<DecodedFrame> {
    if f.plane0.is_null() {
        return None;
    }
    let (w, h) = (f.width as usize, f.height as usize);
    let row_bytes = w.checked_mul(4)?;
    let stride = f.strides[0] as usize;
    if stride < row_bytes {
        return None;
    }
    let total = row_bytes.checked_mul(h)?;
    let src_len = stride.checked_mul(h - 1)?.checked_add(row_bytes)?;
    // SAFETY: helper guarantees `stride * (h - 1) + w * 4` valid bytes during the callback.
    let src = unsafe { std::slice::from_raw_parts(f.plane0, src_len) };
    let pixels: Vec<u8> = if stride == row_bytes {
        src.to_vec()
    } else {
        let mut dst = Vec::with_capacity(total);
        for y in 0..h {
            let start = y * stride;
            dst.extend_from_slice(&src[start..start + row_bytes]);
        }
        dst
    };
    Some(DecodedFrame {
        pts: pts_from_us(f.pts_us),
        data: FrameData::Cpu(CpuFrame::from_bgra(f.width, f.height, pixels.into())),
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
        matrix: decode_matrix(f.matrix, f.height),
        full_range: f.full_range != 0,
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

/// Shared ABI v5 frame callback for both VA-API and Vulkan Video decoders.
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
            return;
        }
        let decoded = match f.kind {
            NSC_KIND_DMABUF => dmabuf_frame(f, sink.released),
            NSC_KIND_BGRA => bgra_frame(f),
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
            matrix: NSC_MATRIX_UNKNOWN,
            full_range: 0,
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
        f8.matrix = NSC_MATRIX_BT709;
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
        f10.matrix = NSC_MATRIX_BT709;
        let FrameData::Cpu(cpu10) = run_cb(&f10).0.pop_front().unwrap().data else {
            panic!("expected CPU frame");
        };
        assert_eq!(&*cpu10.pixels, &*cpu8.pixels);
    }

    #[test]
    fn bad_dmabuf_returns_token_immediately() {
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
