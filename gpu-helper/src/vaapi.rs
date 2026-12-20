//! VA-API decoder backend for noshare-cover-gpu: a thin C wrapper over the
//! cros-codecs stateless VA-API decoders.
//!
//! Frames are decoded into linear NV12 dma-bufs (see Allocator). From there a frame
//! goes one of two ways:
//! - copied out of video memory and passed to the callback as NV12 planes (`NSC_KIND_NV12`),
//!   valid only for the duration of the callback (the plugin converts them on the CPU);
//! - with `nsc_vaapi_export`: converted to RGB by the GPU's video processor, scaled to
//!   the size it is shown at, and passed as a dma-buf (`NSC_KIND_DMABUF`) the compositor
//!   imports as a texture. Nothing is copied to system memory. The picture stays untouched
//!   until the plugin gives its token back (`nsc_vaapi_release`).
//!
//! cros-codecs 0.0.6 limitation: the VA-API path is 8-bit only (NV12).

#![cfg_attr(not(target_os = "linux"), allow(unused))]

use std::ffi::{c_char, c_void};

use crate::{
    FrameCb, NSC_KIND_DMABUF, NSC_KIND_NV12, NSC_MATRIX_BT601, NSC_MATRIX_BT709, NSC_MATRIX_BT2020,
    NSC_MATRIX_UNKNOWN, NSC_RANGE_FULL, NSC_RANGE_LIMITED, NscGpuFrame, VA_CODEC_AV1,
    VA_CODEC_H264, VA_CODEC_HEVC, VA_CODEC_VP8, VA_CODEC_VP9, drain_evicted, guard, next_buffer_id,
    panic_error, write_err,
};

#[cfg(target_os = "linux")]
mod imp {
    use super::*;
    use std::collections::HashMap;
    use std::ffi::{CStr, CString, c_int};
    use std::fs::File;
    use std::io::Cursor;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::rc::Rc;
    use std::sync::{Arc, OnceLock};

    use cros_codecs::codec::av1::parser::{self as av1p, ObuAction, ObuType, ParsedObu};
    use cros_codecs::codec::h264::parser as h264p;
    use cros_codecs::codec::h265::parser as h265p;
    use cros_codecs::decoder::stateless::{DecodeError, DynStatelessVideoDecoder};
    use cros_codecs::decoder::{DecodedHandle, DecoderEvent};
    use cros_codecs::{BlockingMode, Fourcc, FrameLayout, PlaneLayout, Rect, Resolution};
    use cros_codecs_vaapi::codec::vp9::parser as vp9p;
    use cros_codecs_vaapi::libva::{self as va, Display, Surface, UsageHint};
    use cros_codecs_vaapi::video_frame::frame_pool::{FramePool, PooledVideoFrame};
    use cros_codecs_vaapi::video_frame::generic_dma_video_frame::GenericDmaVideoFrame;
    use cros_codecs_vaapi::video_frame::{ReadMapping, VideoFrame};

    type Frame = PooledVideoFrame<Nv12Frame>;

    /// Hard upper bound on decoded coded width/height in pixels (16K).
    const MAX_DIM: u32 = 16_384;
    /// Hard upper bound on DPB + headroom pool frames requested by a stream.
    const MAX_POOL_FRAMES: usize = 64;

    pub struct Dec {
        // field order = drop order: the decoder releases frames and context before the pool and display
        dec: DynStatelessVideoDecoder<Frame>,
        pool: FramePool<Nv12Frame>,
        /// set while frames are handed out in video memory; the ones `vpp_takes` refuses
        /// still come through system memory
        vpp: Option<Vpp>,
        /// `vpp` is there, but the last frame went through system memory
        held_back: bool,
        /// why `vpp` is gone, for the plugin's trace
        note: String,
        /// exported VPP buffer IDs destroyed and ready to be evicted from the shim cache
        pub evicted: Vec<u64>,
        /// tokens of exported buffers still displayed when `vpp` was torn down (token -> buffer_id)
        retired_held: HashMap<u64, u64>,
        /// monotonic DMA-BUF release token counter across any VPP rebuilds
        next_vpp_token: u64,
        display: Rc<Display>,
        // the last frame's planes, copied out of its buffer
        y: Vec<u8>,
        uv: Vec<u8>,
        // H.264 and HEVC output frames in another order than they come in
        reorders: bool,
        /// the colours of the frames, as the stream's headers so far give them
        colour: Colour,
        /// what reads them; gone once it panicked on a packet
        sniffer: Option<Sniffer>,
        pub err: String,
    }

    fn set_cloexec(fd: c_int) {
        if fd >= 0 {
            // SAFETY: setting FD_CLOEXEC on a valid owned file descriptor.
            unsafe {
                libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC);
            }
        }
    }

    mod gbm {
        use std::ffi::{CStr, CString, c_int, c_void};
        use std::sync::Mutex;

        #[repr(C)]
        pub struct Device {
            _p: [u8; 0],
        }
        #[repr(C)]
        pub struct Bo {
            _p: [u8; 0],
        }
        pub const FORMAT_R8: u32 = u32::from_le_bytes(*b"R8  ");
        pub const BO_USE_LINEAR: u32 = 1 << 4;

        pub struct Api {
            pub create_device: unsafe extern "C" fn(c_int) -> *mut Device,
            pub device_destroy: unsafe extern "C" fn(*mut Device),
            pub bo_create: unsafe extern "C" fn(*mut Device, u32, u32, u32, u32) -> *mut Bo,
            pub bo_get_fd: unsafe extern "C" fn(*mut Bo) -> c_int,
            pub bo_get_stride: unsafe extern "C" fn(*mut Bo) -> u32,
            pub bo_destroy: unsafe extern "C" fn(*mut Bo),
        }

        static API: Mutex<Option<&'static Api>> = Mutex::new(None);

        fn dlerror_string() -> String {
            // SAFETY: caller holds `API` mutex and just executed a `dl*` call.
            let err = unsafe { libc::dlerror() };
            if err.is_null() {
                "unknown dlerror".to_string()
            } else {
                // SAFETY: `err` is a valid NUL-terminated C string per POSIX.
                unsafe { CStr::from_ptr(err) }
                    .to_string_lossy()
                    .into_owned()
            }
        }

        unsafe fn load_sym<T: Copy>(handle: *mut c_void, name: &CStr) -> Result<T, String> {
            const {
                assert!(std::mem::size_of::<T>() == std::mem::size_of::<*mut c_void>());
            }
            // SAFETY: `handle` is live and `name` is a valid C string.
            unsafe { libc::dlerror() };
            let ptr = unsafe { libc::dlsym(handle, name.as_ptr()) };
            let err = unsafe { libc::dlerror() };
            if !err.is_null() {
                let msg = unsafe { CStr::from_ptr(err) }.to_string_lossy();
                return Err(format!("{}: {msg}", name.to_string_lossy()));
            }
            if ptr.is_null() {
                return Err(format!("{}: null symbol", name.to_string_lossy()));
            }
            // SAFETY: caller upholds C ABI signature `T`; size checked by const assert.
            Ok(unsafe { std::ptr::read_unaligned((&raw const ptr).cast::<T>()) })
        }

        pub fn load() -> Result<&'static Api, String> {
            let mut slot = API.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(api) = *slot {
                return Ok(api);
            }

            let mut candidates: Vec<String> = Vec::with_capacity(5);
            if let Ok(path) = std::env::var("NOSHARE_COVER_GBM")
                && !path.is_empty()
            {
                candidates.push(path);
            }
            if let Some(path) = option_env!("NSC_LIB_GBM")
                && !path.is_empty()
            {
                candidates.push(path.to_string());
            }
            candidates.push("libgbm.so.1".to_string());
            candidates.push("libgbm.so".to_string());
            candidates.push("/run/opengl-driver/lib/libgbm.so.1".to_string());

            let mut errors = Vec::new();
            for path in &candidates {
                let Ok(cpath) = CString::new(path.as_str()) else {
                    errors.push(format!("{path}: interior NUL"));
                    continue;
                };
                // SAFETY: `cpath` is a valid C string; `RTLD_NODELETE` keeps the system driver library pinned.
                unsafe { libc::dlerror() };
                let handle = unsafe {
                    libc::dlopen(
                        cpath.as_ptr(),
                        libc::RTLD_LAZY | libc::RTLD_LOCAL | libc::RTLD_NODELETE,
                    )
                };
                if handle.is_null() {
                    errors.push(format!("{path}: {}", dlerror_string()));
                    continue;
                }
                // SAFETY: signatures match libgbm C ABI.
                let resolved = unsafe {
                    (|| -> Result<Api, String> {
                        Ok(Api {
                            create_device: load_sym(handle, c"gbm_create_device")?,
                            device_destroy: load_sym(handle, c"gbm_device_destroy")?,
                            bo_create: load_sym(handle, c"gbm_bo_create")?,
                            bo_get_fd: load_sym(handle, c"gbm_bo_get_fd")?,
                            bo_get_stride: load_sym(handle, c"gbm_bo_get_stride")?,
                            bo_destroy: load_sym(handle, c"gbm_bo_destroy")?,
                        })
                    })()
                };
                match resolved {
                    Ok(api) => {
                        let leaked: &'static Api = Box::leak(Box::new(api));
                        *slot = Some(leaked);
                        return Ok(leaked);
                    }
                    Err(e) => errors.push(format!("{path}: {e}")),
                }
            }

            Err(format!("libgbm not found: {}", errors.join("; ")))
        }
    }

    /// Validate a coded resolution and compute `(even_width, even_rows, r8_height)` for a
    /// linear R8 buffer holding NV12 (1.5x height).
    fn validate_coded_size(coded: Resolution) -> Result<(u32, u32, u32), String> {
        if coded.width == 0 || coded.height == 0 {
            return Err("VA-API: empty coded resolution".into());
        }
        if coded.width > MAX_DIM || coded.height > MAX_DIM {
            return Err(format!(
                "VA-API: coded resolution {}x{} exceeds {MAX_DIM}x{MAX_DIM}",
                coded.width, coded.height
            ));
        }
        let width = coded
            .width
            .checked_next_multiple_of(2)
            .ok_or("VA-API: coded width overflow")?;
        let rows = coded
            .height
            .checked_next_multiple_of(2)
            .ok_or("VA-API: coded height overflow")?;
        let r8_height = (rows / 2)
            .checked_mul(3)
            .ok_or("VA-API: coded height overflow")?;
        Ok((width, rows, r8_height))
    }

    /// Decode targets: linear NV12 in one dma-buf. cros-codecs' own GBM frames ask for NV12
    /// with a minigbm-only usage flag, and Mesa's GBM can't allocate NV12 at all on some
    /// drivers (radeonsi), so no decoder could get a frame there. A linear R8 buffer 1.5
    /// times the height holds the same picture and every driver allocates it.
    struct Allocator {
        api: &'static gbm::Api,
        dev: *mut gbm::Device,
        _node: File,
    }

    // The GBM device is only used to allocate, from the decoder's thread.
    unsafe impl Send for Allocator {}
    unsafe impl Sync for Allocator {}

    impl Allocator {
        fn open(node: &str) -> Result<Self, String> {
            let api = gbm::load()?;
            let file = File::options()
                .read(true)
                .write(true)
                .open(node)
                .map_err(|e| format!("GBM on {node}: {e}"))?;
            // SAFETY: a valid fd, kept open as long as the device.
            let dev = unsafe { (api.create_device)(file.as_raw_fd()) };
            if dev.is_null() {
                return Err(format!("GBM on {node}: no device"));
            }
            Ok(Self {
                api,
                dev,
                _node: file,
            })
        }

        fn frame(&self, coded: Resolution) -> Result<Nv12Frame, String> {
            let (width, rows, r8_height) = validate_coded_size(coded)?;
            // SAFETY: a live device; the buffer is released right after its dma-buf is taken
            // (the dma-buf keeps the memory).
            let (fd, stride) = unsafe {
                let bo = (self.api.bo_create)(
                    self.dev,
                    width,
                    r8_height,
                    gbm::FORMAT_R8,
                    gbm::BO_USE_LINEAR,
                );
                if bo.is_null() {
                    return Err(format!("GBM: can't allocate a {width}x{rows} frame"));
                }
                let fd: c_int = (self.api.bo_get_fd)(bo);
                let stride = (self.api.bo_get_stride)(bo) as usize;
                (self.api.bo_destroy)(bo);
                (fd, stride)
            };
            if fd < 0 {
                return Err("GBM: no dma-buf for a frame".into());
            }
            set_cloexec(fd);
            // SAFETY: a new fd we own (wrapped before further checks so it is never leaked).
            let file = unsafe { File::from_raw_fd(fd) };
            if stride < width as usize {
                return Err(format!("GBM: stride {stride} smaller than width {width}"));
            }
            let uv_offset = stride
                .checked_mul(rows as usize)
                .ok_or("GBM: NV12 plane offset overflow")?;
            let sync = file.try_clone().map_err(|e| format!("dma-buf: {e}"))?;
            let offsets = [0, uv_offset];
            let dma = GenericDmaVideoFrame::new(
                vec![file],
                FrameLayout {
                    format: (Fourcc::from(b"NV12"), 0), // DRM_FORMAT_MOD_LINEAR
                    size: coded,
                    planes: offsets
                        .iter()
                        .map(|&offset| PlaneLayout {
                            buffer_index: 0,
                            offset,
                            stride,
                        })
                        .collect(),
                },
            )?;
            Ok(Nv12Frame::new(dma, sync, offsets))
        }
    }

    impl Drop for Allocator {
        fn drop(&mut self) {
            // SAFETY: created in open, destroyed once.
            unsafe { (self.api.device_destroy)(self.dev) };
        }
    }

    struct Mapped {
        mem: *const u8,
        len: usize,
    }

    // The mapping is read-only and lives as long as the frame.
    unsafe impl Send for Mapped {}
    unsafe impl Sync for Mapped {}

    impl std::fmt::Debug for Mapped {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("Mapped").field("len", &self.len).finish()
        }
    }

    impl Drop for Mapped {
        fn drop(&mut self) {
            // SAFETY: mapped in ensure_mapped, unmapped once.
            unsafe { libc::munmap(self.mem.cast_mut().cast(), self.len) };
        }
    }

    /// A decode target, mapped lazily on the first CPU read (so zero-copy VPP frames never
    /// create CPU VMAs for decode targets). Its memory is uncached for the CPU: it is
    /// read only with one sequential copy per plane (see Dec::drain).
    #[derive(Debug)]
    pub struct Nv12Frame {
        dma: GenericDmaVideoFrame,
        sync: File, // the same dma-buf
        mapped: OnceLock<Result<Mapped, String>>,
        offsets: [usize; 2],
    }

    impl Nv12Frame {
        fn new(dma: GenericDmaVideoFrame, sync: File, offsets: [usize; 2]) -> Self {
            Self {
                dma,
                sync,
                mapped: OnceLock::new(),
                offsets,
            }
        }

        fn ensure_mapped(&self) -> Result<&Mapped, String> {
            self.mapped
                .get_or_init(|| {
                    let len = usize::try_from(
                        self.sync
                            .metadata()
                            .map_err(|e| format!("dma-buf: {e}"))?
                            .len(),
                    )
                    .map_err(|e| e.to_string())?;
                    if len == 0 {
                        return Err("dma-buf has zero length".into());
                    }
                    // SAFETY: a read-only shared mapping of the whole dma-buf, unmapped on drop.
                    let mem = unsafe {
                        libc::mmap(
                            std::ptr::null_mut(),
                            len,
                            libc::PROT_READ,
                            libc::MAP_SHARED,
                            self.sync.as_raw_fd(),
                            0,
                        )
                    };
                    if mem == libc::MAP_FAILED {
                        return Err(format!("dma-buf mmap: {}", std::io::Error::last_os_error()));
                    }
                    Ok(Mapped {
                        mem: mem.cast(),
                        len,
                    })
                })
                .as_ref()
                .map_err(Clone::clone)
        }

        fn sync(&self, flags: u64) {
            #[repr(C)]
            struct DmaBufSync {
                flags: u64,
            }
            const DMA_BUF_IOCTL_SYNC: libc::c_ulong = 0x4008_6200; // _IOW('b', 0, struct dma_buf_sync)
            // SAFETY: a dma-buf fd and the struct the ioctl takes; on failure the read still works,
            // only without the driver's cache handling.
            unsafe {
                libc::ioctl(
                    self.sync.as_raw_fd(),
                    DMA_BUF_IOCTL_SYNC,
                    &DmaBufSync { flags },
                )
            };
        }
    }

    const DMA_BUF_SYNC_READ: u64 = 1;
    const DMA_BUF_SYNC_END: u64 = 4;

    /// The planes of an Nv12Frame, between the dma-buf's begin and end of a CPU read.
    struct Nv12Read<'a> {
        frame: &'a Nv12Frame,
        mapped: &'a Mapped,
    }

    impl<'a> ReadMapping<'a> for Nv12Read<'a> {
        fn get(&self) -> Vec<&[u8]> {
            let f = self.frame;
            let len = self.mapped.len;
            // SAFETY: the mapping is len bytes and lives as long as the frame.
            let mem = unsafe { std::slice::from_raw_parts(self.mapped.mem, len) };
            f.offsets
                .iter()
                .zip(f.get_plane_size())
                .map(|(&start, size)| {
                    let s = start.min(len);
                    let e = start.saturating_add(size).min(len);
                    &mem[s..e]
                })
                .collect()
        }
    }

    impl Drop for Nv12Read<'_> {
        fn drop(&mut self) {
            self.frame.sync(DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
        }
    }

    impl VideoFrame for Nv12Frame {
        type MemDescriptor = <GenericDmaVideoFrame as VideoFrame>::MemDescriptor;
        type NativeHandle = <GenericDmaVideoFrame as VideoFrame>::NativeHandle;

        fn fourcc(&self) -> Fourcc {
            self.dma.fourcc()
        }

        fn resolution(&self) -> Resolution {
            self.dma.resolution()
        }

        fn get_plane_size(&self) -> Vec<usize> {
            self.dma.get_plane_size()
        }

        fn get_plane_pitch(&self) -> Vec<usize> {
            self.dma.get_plane_pitch()
        }

        fn map<'a>(&'a self) -> Result<Box<dyn ReadMapping<'a> + 'a>, String> {
            let mapped = self.ensure_mapped()?;
            self.sync(DMA_BUF_SYNC_READ); // START is 0
            Ok(Box::new(Nv12Read {
                frame: self,
                mapped,
            }))
        }

        fn to_native_handle(&self, display: &Rc<Display>) -> Result<Self::NativeHandle, String> {
            self.dma.to_native_handle(display)
        }
    }

    /// Extra frames to keep in the pool above the minimum, so the decoder doesn't
    /// hit NotEnoughOutputBuffers while we copy a frame out.
    const POOL_HEADROOM: usize = 2;

    /// The VA drivers of a render node's GPU, from its kernel driver: libva's own table
    /// (va_drm_utils.c), which it uses only when LIBVA_DRIVER_NAME isn't set.
    fn node_drivers(node: &str) -> &'static [&'static str] {
        let driver = std::fs::canonicalize(node).ok().and_then(|p| {
            let name = p.file_name()?.to_str()?.to_owned();
            let link = std::fs::read_link(format!("/sys/class/drm/{name}/device/driver")).ok()?;
            Some(link.file_name()?.to_str()?.to_owned())
        });
        match driver.as_deref() {
            Some("amdgpu") => &["radeonsi"],
            Some("radeon") => &["r600", "radeonsi"],
            Some("i915") => &["iHD", "i965"],
            Some("xe") => &["iHD"],
            Some("nouveau") => &["nouveau"],
            Some("nvidia") => &["nvidia"],
            _ => &[],
        }
    }

    /// LIBVA_DRIVER_NAME applies to every device: with an NVIDIA card next to an AMD or Intel
    /// one and LIBVA_DRIVER_NAME=nvidia (usual on such setups), libva loads the NVIDIA driver
    /// for the other GPU's render node too, and it fails there. When it names another GPU's
    /// driver, the node's own is loaded instead.
    fn driver_for(node: &str) -> Option<CString> {
        let wanted = std::env::var("LIBVA_DRIVER_NAME").ok()?;
        let own = node_drivers(node);
        if own.is_empty() || own.contains(&wanted.as_str()) {
            return None;
        }
        CString::new(own[0]).ok()
    }

    // ISO/IEC 23091-4 (H.273) matrix code points
    const MATRIX_RGB: u8 = 0;
    const MATRIX_BT709: u8 = 1;
    const MATRIX_UNSPECIFIED: u32 = 2;
    const MATRIX_BT601: u8 = 6;
    const MATRIX_BT2020: u8 = 9;

    /// Map an H.273 matrix code point resolved by `Colour::matrix_for` to the ABI v7
    /// `NSC_MATRIX_*` tag.
    fn h273_to_nsc_matrix(matrix: u8) -> u8 {
        match matrix {
            MATRIX_BT601 => NSC_MATRIX_BT601,
            MATRIX_BT709 => NSC_MATRIX_BT709,
            MATRIX_BT2020 => NSC_MATRIX_BT2020,
            _ => NSC_MATRIX_UNKNOWN,
        }
    }

    /// The colours a stream's headers give its pictures: the YCbCr matrix (an H.273 code
    /// point) and whether the samples use the full 0-255 range.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Colour {
        pub matrix: u32,
        pub full_range: bool,
    }

    impl Default for Colour {
        /// What a stream that says nothing means: the matrix left to the player, 16-235.
        fn default() -> Self {
            Self {
                matrix: MATRIX_UNSPECIFIED,
                full_range: false,
            }
        }
    }

    impl Colour {
        /// The matrix a `height` lines tall picture is converted with, the way the plugin's
        /// NVDEC decoder picks it: BT.709, BT.601 or BT.2020 as named; a stream that names
        /// none or another one is BT.709 from 720 lines up and BT.601 below.
        pub fn matrix_for(self, height: u32) -> u8 {
            match self.matrix {
                1 => MATRIX_BT709,
                9 | 10 => MATRIX_BT2020,
                5 | 6 => MATRIX_BT601,
                _ if height >= 720 => MATRIX_BT709,
                _ => MATRIX_BT601,
            }
        }

        fn signalled(present: bool, matrix: u32, full_range: bool) -> Self {
            Self {
                matrix: if present { matrix } else { MATRIX_UNSPECIFIED },
                full_range,
            }
        }
    }

    /// Reads the colours out of the headers in the packets: VA-API decodes the pictures but
    /// doesn't say what their samples mean. A parser of its own next to the decoder's, which
    /// lives inside cros-codecs.
    pub enum Sniffer {
        H264(h264p::Parser),
        H265(h265p::Parser),
        Vp9(vp9p::Parser),
        Av1(Box<av1p::Parser>), // 17 KB
        /// VP8 names no matrix or range: the height decides, as for VP8 on the CPU (vpx.rs)
        Vp8,
    }

    /// Where the NAL units of an Annex B packet start: the position of each start code.
    fn start_codes(data: &[u8]) -> impl Iterator<Item = usize> + '_ {
        let mut from = 0;
        std::iter::from_fn(move || {
            let at = from + data.get(from..)?.windows(3).position(|w| w == [0, 0, 1])?;
            from = at + 3;
            Some(at)
        })
    }

    impl Sniffer {
        pub fn new(codec: u32) -> Option<Self> {
            Some(match codec {
                VA_CODEC_H264 => Self::H264(Default::default()),
                VA_CODEC_HEVC => Self::H265(Default::default()),
                VA_CODEC_VP8 => Self::Vp8,
                VA_CODEC_VP9 => Self::Vp9(Default::default()),
                VA_CODEC_AV1 => Self::Av1(Box::default()),
                _ => return None,
            })
        }

        /// The colours the headers in this packet give, if it has any. The parameter sets
        /// come before the first slice (sequence headers before the first frame), so the
        /// rest of the packet isn't looked at.
        pub fn colour(&mut self, data: &[u8]) -> Option<Colour> {
            let mut found = None;
            match self {
                Self::H264(parser) => {
                    for at in start_codes(data) {
                        match data.get(at + 3).map(|b| b & 0x1f) {
                            Some(7) => {
                                let mut cursor = Cursor::new(&data[at..]);
                                let Ok(nalu) = h264p::Nalu::next(&mut cursor) else {
                                    break;
                                };
                                if let Ok(sps) = parser.parse_sps(&nalu) {
                                    let vui = &sps.vui_parameters;
                                    let signal = sps.vui_parameters_present_flag
                                        && vui.video_signal_type_present_flag;
                                    found = Some(Colour::signalled(
                                        signal && vui.colour_description_present_flag,
                                        u32::from(vui.matrix_coefficients),
                                        signal && vui.video_full_range_flag,
                                    ));
                                }
                            }
                            Some(1..=5) | None => break, // slices
                            Some(_) => {}
                        }
                    }
                }
                Self::H265(parser) => {
                    for at in start_codes(data) {
                        match data.get(at + 3).map(|b| (b >> 1) & 0x3f) {
                            Some(33) => {
                                let mut cursor = Cursor::new(&data[at..]);
                                let Ok(nalu) = h265p::Nalu::next(&mut cursor) else {
                                    break;
                                };
                                if let Ok(sps) = parser.parse_sps(&nalu) {
                                    let vui = &sps.vui_parameters;
                                    let signal = sps.vui_parameters_present_flag
                                        && vui.video_signal_type_present_flag;
                                    found = Some(Colour::signalled(
                                        signal && vui.colour_description_present_flag,
                                        vui.matrix_coeffs,
                                        signal && vui.video_full_range_flag,
                                    ));
                                }
                            }
                            Some(0..=31) | None => break, // slices
                            Some(_) => {}
                        }
                    }
                }
                Self::Vp9(parser) => {
                    // only a keyframe carries the colour config (in profile 0, which is all
                    // VA-API takes here); a frame shown again has no header of its own
                    let frames = if data.is_empty() {
                        Vec::new()
                    } else {
                        parser.parse_chunk(data).unwrap_or_default()
                    };
                    for f in frames {
                        let h = &f.header;
                        if h.show_existing_frame || h.frame_type != vp9p::FrameType::KeyFrame {
                            continue;
                        }
                        let matrix = match h.color_space {
                            vp9p::ColorSpace::Bt601 => 5,
                            vp9p::ColorSpace::Bt709 => 1,
                            vp9p::ColorSpace::Smpte170 => 6,
                            vp9p::ColorSpace::Smpte240 => 7,
                            vp9p::ColorSpace::Bt2020 => 9,
                            vp9p::ColorSpace::CsSrgb => u32::from(MATRIX_RGB),
                            vp9p::ColorSpace::Unknown | vp9p::ColorSpace::Reserved2 => {
                                MATRIX_UNSPECIFIED
                            }
                        };
                        found = Some(Colour {
                            matrix,
                            full_range: h.color_range == vp9p::ColorRange::FullSwing,
                        });
                    }
                }
                Self::Av1(parser) => {
                    let mut rest = data;
                    while !rest.is_empty() {
                        let used = match parser.read_obu(rest) {
                            Ok(ObuAction::Drop(n)) => n as usize,
                            Ok(ObuAction::Process(obu)) => {
                                let used = obu.bytes_used;
                                match obu.header.obu_type {
                                    ObuType::SequenceHeader => {
                                        if let Ok(ParsedObu::SequenceHeader(seq)) =
                                            parser.parse_obu(obu)
                                        {
                                            let c = &seq.color_config;
                                            found = Some(Colour::signalled(
                                                c.color_description_present_flag,
                                                c.matrix_coefficients as u32,
                                                c.color_range,
                                            ));
                                        }
                                    }
                                    ObuType::FrameHeader | ObuType::Frame | ObuType::TileGroup => {
                                        break;
                                    }
                                    _ => {}
                                }
                                used
                            }
                            Err(_) => break,
                        };
                        match rest.get(used..) {
                            Some(next) if used > 0 => rest = next,
                            _ => break,
                        }
                    }
                }
                Self::Vp8 => {}
            }
            found
        }
    }

    /// The colours from this packet's headers on. A parser that panics on one is dropped,
    /// so the panic isn't printed again for every packet, and the colours stay what they
    /// were: a picture slightly off is better than none.
    fn sniff(sniffer: &mut Option<Sniffer>, colour: &mut Colour, data: &[u8]) {
        let Some(s) = sniffer.as_mut() else {
            return;
        };
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| s.colour(data))) {
            Ok(Some(c)) => *colour = c,
            Ok(None) => {}
            Err(_) => *sniffer = None,
        }
    }

    /// The part of a `res` frame within its two copied NV12 planes, `len` bytes each with
    /// rows `pitch` bytes apart: what the plugin may read out of them. A row of the UV plane
    /// takes two bytes per two pixels, and two for the last pixel of an odd width too.
    pub fn fit(res: (u32, u32), pitch: [usize; 2], len: [usize; 2]) -> (u32, u32) {
        let w = pitch[0].min(pitch[1] / 2 * 2);
        let h = (len[0] / pitch[0].max(1)).min(len[1] / pitch[1].max(1) * 2);
        let clamp = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
        (res.0.min(clamp(w)), res.1.min(clamp(h)))
    }

    /// Clamp a visible crop rectangle to lie inside `coded`, returning `(x, y, width, height)`.
    fn clamp_crop(rect: Rect, coded: Resolution) -> (u32, u32, u32, u32) {
        if rect.x >= coded.width || rect.y >= coded.height {
            return (0, 0, 0, 0);
        }
        let max_w = coded.width - rect.x;
        let max_h = coded.height - rect.y;
        (
            rect.x,
            rect.y,
            rect.width.min(max_w),
            rect.height.min(max_h),
        )
    }

    /// Copy the cropped NV12 region `(crop_x, crop_y, width, height)` out of `src_y`/`src_uv`
    /// (with row strides `pitch`) into `dst_y`/`dst_uv`.
    ///
    /// Returns `(out_w, out_h, y_stride, uv_stride)`.
    /// When `crop_x == 0 && crop_y == 0`, performs a single sequential copy per plane so
    /// uncached DMA-BUF reads stay fast; when either crop origin is non-zero, copies tightly
    /// packed visible rows with checked bounds.
    fn copy_cropped_nv12(
        src_y: &[u8],
        src_uv: &[u8],
        pitch: [usize; 2],
        crop: (u32, u32, u32, u32),
        dst_y: &mut Vec<u8>,
        dst_uv: &mut Vec<u8>,
    ) -> (u32, u32, usize, usize) {
        let (crop_x, crop_y, req_w, req_h) = crop;
        dst_y.clear();
        dst_uv.clear();
        if req_w == 0 || req_h == 0 || pitch[0] == 0 || pitch[1] == 0 {
            return (0, 0, 0, 0);
        }
        if crop_x == 0 && crop_y == 0 {
            // One sequential read per plane: the decode buffer is uncached for the CPU.
            dst_y.extend_from_slice(src_y);
            dst_uv.extend_from_slice(src_uv);
            let (w, h) = fit((req_w, req_h), pitch, [dst_y.len(), dst_uv.len()]);
            return (w, h, pitch[0], pitch[1]);
        }

        let (cx, cy) = (crop_x as usize, crop_y as usize);
        let uv_x = (cx / 2) * 2;
        let uv_y = cy / 2;
        let max_y_w = pitch[0].saturating_sub(cx);
        let max_uv_w = pitch[1].saturating_sub(uv_x) / 2 * 2;
        let out_w = (req_w as usize).min(max_y_w).min(max_uv_w);
        if out_w == 0 {
            return (0, 0, 0, 0);
        }
        let uv_row = out_w.div_ceil(2) * 2;

        let avail_y_rows = cy
            .checked_mul(pitch[0])
            .and_then(|o| o.checked_add(cx))
            .and_then(|o| o.checked_add(out_w))
            .filter(|&first_end| first_end <= src_y.len())
            .map_or(0, |first_end| 1 + (src_y.len() - first_end) / pitch[0]);
        let avail_uv_rows = uv_y
            .checked_mul(pitch[1])
            .and_then(|o| o.checked_add(uv_x))
            .and_then(|o| o.checked_add(uv_row))
            .filter(|&first_end| first_end <= src_uv.len())
            .map_or(0, |first_end| 1 + (src_uv.len() - first_end) / pitch[1]);

        let out_h = (req_h as usize)
            .min(avail_y_rows)
            .min(avail_uv_rows.saturating_mul(2));
        if out_h == 0 {
            return (0, 0, 0, 0);
        }
        let out_uv_h = out_h.div_ceil(2);
        let (Some(y_bytes), Some(uv_bytes)) =
            (out_w.checked_mul(out_h), uv_row.checked_mul(out_uv_h))
        else {
            return (0, 0, 0, 0);
        };
        dst_y.reserve(y_bytes);
        dst_uv.reserve(uv_bytes);

        for r in 0..out_h {
            let Some(start) = (cy + r)
                .checked_mul(pitch[0])
                .and_then(|o| o.checked_add(cx))
            else {
                return (0, 0, 0, 0);
            };
            let Some(slice) = start.checked_add(out_w).and_then(|e| src_y.get(start..e)) else {
                return (0, 0, 0, 0);
            };
            dst_y.extend_from_slice(slice);
        }
        for cr in 0..out_uv_h {
            let Some(start) = (uv_y + cr)
                .checked_mul(pitch[1])
                .and_then(|o| o.checked_add(uv_x))
            else {
                return (0, 0, 0, 0);
            };
            let Some(slice) = start.checked_add(uv_row).and_then(|e| src_uv.get(start..e)) else {
                return (0, 0, 0, 0);
            };
            dst_uv.extend_from_slice(slice);
        }

        let (Ok(w), Ok(h)) = (u32::try_from(out_w), u32::try_from(out_h)) else {
            return (0, 0, 0, 0);
        };
        (w, h, out_w, uv_row)
    }

    /// `VAProcColorProperties` (va_vpp.h).
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct ColorProperties {
        chroma_sample_location: u8,
        color_range: u8,
        colour_primaries: u8,
        transfer_characteristics: u8,
        matrix_coefficients: u8,
        reserved: [u8; 3],
    }

    /// `VAProcPipelineParameterBuffer` (va_vpp.h, LP64): what the video processor is asked
    /// to do with one picture. The vendored bindings leave it out.
    #[repr(C)]
    struct ProcPipeline {
        surface: va::VASurfaceID,
        surface_region: *const va::VARectangle,
        surface_color_standard: u32,
        output_region: *const va::VARectangle,
        output_background_color: u32,
        output_color_standard: u32,
        pipeline_flags: u32,
        filter_flags: u32,
        filters: *mut va::VABufferID,
        num_filters: u32,
        forward_references: *mut va::VASurfaceID,
        num_forward_references: u32,
        backward_references: *mut va::VASurfaceID,
        num_backward_references: u32,
        rotation_state: u32,
        blend_state: *const c_void,
        mirror_state: u32,
        additional_outputs: *mut va::VASurfaceID,
        num_additional_outputs: u32,
        input_surface_flag: u32,
        output_surface_flag: u32,
        input_color_properties: ColorProperties,
        output_color_properties: ColorProperties,
        processing_mode: u32,
        output_hdr_metadata: *mut c_void,
        va_reserved: [u32; 16],
    }

    // VAProcColorStandardType: the colours are spelled out in ColorProperties
    const COLOR_EXPLICIT: u32 = 13;
    // ISO/IEC 23001-8 (H.273) code points
    const PRIMARIES_BT709: u8 = 1;
    const PRIMARIES_BT470BG: u8 = 5;
    const TRANSFER_BT709: u8 = 1;

    /// The primaries named on both sides of the video processor for a frame with this
    /// YCbCr `matrix`. Asked for explicit colours, Intel's iHD (VpSetColorStandardExplictly)
    /// and AMD's VPE (si_vpe.c, which Mesa 26.2 still tries before its shader compositor)
    /// take the matrix from the primaries, not from matrix_coefficients.
    fn primaries_for(matrix: u8) -> u8 {
        if matrix == MATRIX_BT601 {
            PRIMARIES_BT470BG
        } else {
            PRIMARIES_BT709
        }
    }

    /// What `draw` asks the video processor for: the input's colours as the stream gives
    /// them (`matrix`, `full_range`) and full-range RGB out, both sides with the same
    /// primaries and transfer.
    fn colour_properties(matrix: u8, full_range: bool) -> (ColorProperties, ColorProperties) {
        let primaries = primaries_for(matrix);
        let input = ColorProperties {
            color_range: (if full_range {
                va::VA_SOURCE_RANGE_FULL
            } else {
                va::VA_SOURCE_RANGE_REDUCED
            }) as u8,
            colour_primaries: primaries,
            transfer_characteristics: TRANSFER_BT709,
            matrix_coefficients: matrix,
            ..Default::default()
        };
        let output = ColorProperties {
            color_range: va::VA_SOURCE_RANGE_FULL as u8,
            colour_primaries: primaries,
            transfer_characteristics: TRANSFER_BT709,
            matrix_coefficients: MATRIX_RGB,
            ..Default::default()
        };
        (input, output)
    }

    /// Whether a frame with this YCbCr `matrix` (from `Colour::matrix_for`) is given to the
    /// video processor.
    fn vpp_takes(matrix: u8) -> bool {
        matrix != MATRIX_BT2020
    }

    /// Why a frame `vpp_takes` refuses comes through system memory, for the plugin's trace.
    const HELD_BACK: &str =
        "a BT.2020 frame is converted on the CPU: most video processors would use BT.709 for it";

    /// Whether frames come in video memory right now, and if not, why.
    fn in_video_memory(vpp: bool, held_back: bool, note: &str) -> (bool, &str) {
        match (vpp, held_back) {
            (true, false) => (true, ""),
            (true, true) => (false, HELD_BACK),
            (false, _) => (false, note),
        }
    }

    fn check(what: &str, status: va::VAStatus) -> Result<(), String> {
        if status as u32 == va::VA_STATUS_SUCCESS {
            return Ok(());
        }
        // SAFETY: vaErrorStr returns a static string for any status.
        let text = unsafe { CStr::from_ptr(va::vaErrorStr(status)) }.to_string_lossy();
        Err(format!("{what}: {text}"))
    }

    /// How a picture in video memory is reached from outside: its dma-buf and layout.
    struct Exported {
        fd: OwnedFd,
        drm_format: u32,
        modifier: u64,
        offset: u32,
        pitch: u32,
    }

    /// An RGB picture in video memory: the video processor draws a frame into it, the
    /// compositor shows it.
    struct OutBuf {
        id: u64,
        size: (u32, u32),
        surface: Surface<()>,
        /// Taken after the first frame was drawn: a driver may still replace the memory
        /// of a fresh surface when it is first used.
        exported: Option<Exported>,
    }

    /// At most this many pictures at a time: the one on screen, the one waiting to be
    /// picked up, and a small transition buffer.
    const MAX_OUT: usize = 4;
    /// Keep all ring slots warm during active playback to avoid mid-stream realloc/re-import
    /// churn on 60 fps streams; excess free surfaces are dropped on `idle()` or `resize()`.
    const FREE_KEEP: usize = MAX_OUT;
    /// The video processor isn't asked for anything smaller.
    const MIN_OUT: u32 = 16;

    /// NV12 frames to RGB pictures the compositor can import, on the GPU.
    struct Vpp {
        display: Rc<Display>,
        config: va::VAConfigID,
        /// for pictures of `size`
        context: Option<va::VAContextID>,
        size: (u32, u32),
        /// the size the pictures are shown at (0 = unknown)
        target: (u32, u32),
        /// pictures of `size` nobody holds
        free: Vec<OutBuf>,
        /// by token: with the plugin until it gives the token back
        held: HashMap<u64, OutBuf>,
        /// buffer IDs of destroyed exported surfaces awaiting shim eviction
        evicted: Vec<u64>,
        next_token: u64,
    }

    impl Vpp {
        fn new(display: &Rc<Display>, next_token: u64) -> Result<Self, String> {
            let mut config: va::VAConfigID = 0;
            // SAFETY: a live display; no attributes; config is written on success.
            check("video processor", unsafe {
                va::vaCreateConfig(
                    display.handle(),
                    va::VAProfile::VAProfileNone,
                    va::VAEntrypoint::VAEntrypointVideoProc,
                    std::ptr::null_mut(),
                    0,
                    &mut config,
                )
            })?;
            Ok(Self {
                display: Rc::clone(display),
                config,
                context: None,
                size: (0, 0),
                target: (0, 0),
                free: Vec::new(),
                held: HashMap::new(),
                evicted: Vec::new(),
                next_token,
            })
        }

        fn clear_free(&mut self) {
            for out in self.free.drain(..) {
                if out.exported.is_some() && out.id != 0 {
                    self.evicted.push(out.id);
                }
            }
        }

        /// The size a `res` frame comes out at: halved as long as it still covers the
        /// size it is shown at, like the plugin's CPU path does.
        fn out_size(&self, res: (u32, u32)) -> (u32, u32) {
            let (mut w, mut h) = res;
            let (tw, th) = self.target;
            if tw > 0 && th > 0 {
                while w / 2 >= tw.max(MIN_OUT) && h / 2 >= th.max(MIN_OUT) {
                    (w, h) = (w / 2, h / 2);
                }
            }
            (w, h)
        }

        fn drop_context(&mut self) {
            if let Some(ctx) = self.context.take() {
                // SAFETY: created by us, destroyed once.
                unsafe { va::vaDestroyContext(self.display.handle(), ctx) };
            }
        }

        /// Pictures are `size` from now on. The ones still out stay as they are and are
        /// dropped when they come back.
        fn resize(&mut self, size: (u32, u32)) -> Result<(), String> {
            self.clear_free();
            self.drop_context();
            self.size = size;
            let mut ctx: va::VAContextID = 0;
            // SAFETY: a live display and config; no render targets are named (as ffmpeg does).
            check("video processor context", unsafe {
                va::vaCreateContext(
                    self.display.handle(),
                    self.config,
                    size.0 as c_int,
                    size.1 as c_int,
                    va::VA_PROGRESSIVE as c_int,
                    std::ptr::null_mut(),
                    0,
                    &mut ctx,
                )
            })?;
            self.context = Some(ctx);
            Ok(())
        }

        fn new_out(&mut self) -> Result<OutBuf, String> {
            let hint = UsageHint::USAGE_HINT_VPP_WRITE | UsageHint::USAGE_HINT_EXPORT;
            // X, not A: the compositor must not blend by whatever the driver leaves in alpha
            let mut surfaces = [va::VA_FOURCC_BGRX, va::VA_FOURCC_BGRA]
                .into_iter()
                .find_map(|fourcc| {
                    self.display
                        .create_surfaces(
                            va::VA_RT_FORMAT_RGB32,
                            Some(fourcc),
                            self.size.0,
                            self.size.1,
                            Some(hint),
                            vec![()],
                        )
                        .ok()
                })
                .ok_or("the GPU has no RGB surface for the video processor")?;
            let surface = surfaces.pop().ok_or("no RGB surface")?;
            Ok(OutBuf {
                id: next_buffer_id(),
                size: self.size,
                surface,
                exported: None,
            })
        }

        /// `input` (NV12, visible `crop` `(x, y, w, h)` of it is the picture) drawn into `out`,
        /// scaled to its size.
        fn draw(
            &self,
            input: va::VASurfaceID,
            crop: (u32, u32, u32, u32),
            (matrix, full_range): (u8, bool),
            out: &OutBuf,
        ) -> Result<(), String> {
            let ctx = self.context.ok_or("no video processor context")?;
            let dpy = self.display.handle();
            let region = va::VARectangle {
                x: i16::try_from(crop.0).map_err(|_| "crop_x exceeds i16")?,
                y: i16::try_from(crop.1).map_err(|_| "crop_y exceeds i16")?,
                width: u16::try_from(crop.2).map_err(|_| "frame too wide")?,
                height: u16::try_from(crop.3).map_err(|_| "frame too tall")?,
            };
            // SAFETY: all-zero is valid for this C struct (no filters, no references).
            let mut p: ProcPipeline = unsafe { std::mem::zeroed() };
            p.surface = input;
            p.surface_region = &region;
            let (input, output) = colour_properties(matrix, full_range);
            p.surface_color_standard = COLOR_EXPLICIT;
            p.input_color_properties = input;
            p.output_color_standard = COLOR_EXPLICIT;
            p.output_color_properties = output;
            let mut buf: va::VABufferID = 0;
            // SAFETY: the driver copies `p` (and what it points to is alive) within the calls;
            // the buffer is destroyed whether rendering worked or not.
            unsafe {
                check(
                    "video processor buffer",
                    va::vaCreateBuffer(
                        dpy,
                        ctx,
                        va::VABufferType::VAProcPipelineParameterBufferType,
                        size_of::<ProcPipeline>() as u32,
                        1,
                        (&raw mut p).cast(),
                        &mut buf,
                    ),
                )?;
                let drawn = check(
                    "vaBeginPicture",
                    va::vaBeginPicture(dpy, ctx, out.surface.id()),
                )
                .and_then(|()| {
                    check(
                        "vaRenderPicture",
                        va::vaRenderPicture(dpy, ctx, &mut buf, 1),
                    )
                })
                .and_then(|()| check("vaEndPicture", va::vaEndPicture(dpy, ctx)));
                va::vaDestroyBuffer(dpy, buf);
                drawn?;
                check("vaSyncSurface", va::vaSyncSurface(dpy, out.surface.id()))
            }
        }

        fn export(surface: &Surface<()>) -> Result<Exported, String> {
            let mut desc = surface
                .export_prime()
                .map_err(|e| format!("exporting the picture: {e}"))?;
            let layer = desc.layers.first().ok_or("exported picture has no layer")?;
            if layer.num_planes != 1 || desc.layers.len() != 1 {
                return Err("exported picture isn't a single RGB plane".into());
            }
            // the alpha byte carries nothing: tell the compositor so
            const ARGB: u32 = u32::from_le_bytes(*b"AR24");
            const ABGR: u32 = u32::from_le_bytes(*b"AB24");
            let drm_format = match layer.drm_format {
                ARGB => u32::from_le_bytes(*b"XR24"),
                ABGR => u32::from_le_bytes(*b"XB24"),
                other => other,
            };
            let (offset, pitch) = (layer.offset[0], layer.pitch[0]);
            let index = usize::from(layer.object_index[0]);
            if index >= desc.objects.len() {
                return Err("exported picture names no dma-buf".into());
            }
            let object = desc.objects.swap_remove(index);
            set_cloexec(object.fd.as_raw_fd());
            Ok(Exported {
                fd: object.fd,
                drm_format,
                modifier: object.drm_format_modifier,
                offset,
                pitch,
            })
        }

        /// One decoded frame as an RGB picture. `Ok(None)`: every picture is out right
        /// now, this frame has to go the other way. `Err`: the GPU can't do it at all.
        fn frame(
            &mut self,
            vf: &Frame,
            crop: (u32, u32, u32, u32),
            pts_us: i64,
            (matrix, full_range): (u8, bool),
        ) -> Result<Option<NscGpuFrame>, String> {
            let res = (crop.2, crop.3);
            if res.0 < MIN_OUT || res.1 < MIN_OUT {
                return Err("the video is too small for the video processor".into());
            }
            let size = self.out_size(res);
            if size != self.size || self.context.is_none() {
                self.resize(size)?;
            }
            let mut out = match self.free.pop() {
                Some(b) => b,
                None if self.held.len() < MAX_OUT => self.new_out()?,
                None => return Ok(None),
            };
            // the decoded frame as a surface of its own, only for this one drawing
            let input = vf.to_native_handle(&self.display)?;
            self.draw(input.id(), crop, (matrix, full_range), &out)?;
            if out.exported.is_none() {
                out.exported = Some(Self::export(&out.surface)?);
            }
            let e = out.exported.as_ref().ok_or("picture not exported")?;
            let token = self.next_token;
            self.next_token += 1;
            let frame = NscGpuFrame {
                pts_us,
                modifier: e.modifier,
                token,
                buffer_id: out.id,
                plane0: std::ptr::null(),
                plane1: std::ptr::null(),
                width: size.0,
                height: size.1,
                kind: NSC_KIND_DMABUF,
                fourcc: e.drm_format,
                num_planes: 1,
                fds: [e.fd.as_raw_fd(), -1, -1, -1],
                offsets: [e.offset, 0, 0, 0],
                strides: [e.pitch, 0, 0, 0],
                color_matrix: h273_to_nsc_matrix(matrix),
                color_range: if full_range {
                    NSC_RANGE_FULL
                } else {
                    NSC_RANGE_LIMITED
                },
                _pad: [0; 2],
            };
            self.held.insert(token, out);
            Ok(Some(frame))
        }

        /// The pixels of a picture that is out, for tests: rows of 4 bytes per pixel, as its
        /// DRM format has them.
        fn read(&self, buffer: u64, out: &mut [u8]) -> Result<(), String> {
            let buf = self
                .held
                .values()
                .find(|b| b.id == buffer)
                .ok_or("no such picture")?;
            let (w, h) = (buf.size.0 as usize, buf.size.1 as usize);
            let row_bytes = w.checked_mul(4).ok_or("picture width overflow")?;
            let total_bytes = row_bytes.checked_mul(h).ok_or("picture size overflow")?;
            if out.len() < total_bytes {
                return Err("buffer too small for the picture".into());
            }
            let image = va::Image::derive_from(&buf.surface, buf.size)
                .map_err(|e| format!("reading the picture: {e}"))?;
            let (offset, pitch) = (
                image.image().offsets[0] as usize,
                image.image().pitches[0] as usize,
            );
            let data: &[u8] = image.as_ref();
            for (y, row) in out[..total_bytes].chunks_exact_mut(row_bytes).enumerate() {
                let from = y
                    .checked_mul(pitch)
                    .and_then(|o| o.checked_add(offset))
                    .ok_or("picture offset overflow")?;
                let end = from
                    .checked_add(row_bytes)
                    .ok_or("picture offset overflow")?;
                row.copy_from_slice(data.get(from..end).ok_or("picture is cut short")?);
            }
            Ok(())
        }

        /// The plugin is done with the picture behind `token`: it can take the next frame.
        fn release(&mut self, token: u64) {
            if let Some(out) = self.held.remove(&token) {
                if out.size == self.size && self.free.len() < FREE_KEEP {
                    self.free.push(out);
                } else if out.exported.is_some() && out.id != 0 {
                    self.evicted.push(out.id);
                }
            }
        }

        /// Nobody is watching: drop idle RGB surfaces and the VPP context to free VRAM.
        fn idle(&mut self) {
            self.clear_free();
            self.drop_context();
        }
    }

    impl Drop for Vpp {
        fn drop(&mut self) {
            self.drop_context();
            // SAFETY: created in new, destroyed once; the pictures go with the fields.
            unsafe { va::vaDestroyConfig(self.display.handle(), self.config) };
        }
    }

    pub fn open(node: &str, codec: u32) -> Result<Dec, String> {
        let driver = driver_for(node);
        let display =
            Display::open_drm_display_with_driver(node, driver.as_deref()).map_err(|e| {
                match &driver {
                    Some(d) => format!("VA-API on {node} ({}): {e}", d.to_string_lossy()),
                    None => format!("VA-API on {node}: {e}"),
                }
            })?;
        let alloc = Arc::new(Allocator::open(node)?);
        let pool = FramePool::new(move |si| alloc.frame(si.coded_resolution));
        let bm = BlockingMode::Blocking;
        let d = Rc::clone(&display);
        let dec: DynStatelessVideoDecoder<Frame> = match codec {
            VA_CODEC_H264 => cros_codecs_vaapi::new_h264_vaapi(d, bm),
            VA_CODEC_HEVC => cros_codecs_vaapi::new_h265_vaapi(d, bm),
            VA_CODEC_VP8 => cros_codecs_vaapi::new_vp8_vaapi(d, bm),
            VA_CODEC_VP9 => cros_codecs_vaapi::new_vp9_vaapi(d, bm),
            VA_CODEC_AV1 => cros_codecs_vaapi::new_av1_vaapi(d, bm),
            other => return Err(format!("unknown codec {other}")),
        }
        .map_err(|e| format!("VA-API can't decode this codec on {node}: {e}"))?;
        Ok(Dec {
            dec,
            pool,
            vpp: None,
            held_back: false,
            note: String::new(),
            evicted: Vec::new(),
            retired_held: HashMap::new(),
            next_vpp_token: 1,
            display,
            y: Vec::new(),
            uv: Vec::new(),
            reorders: matches!(codec, VA_CODEC_H264 | VA_CODEC_HEVC),
            colour: Colour::default(),
            sniffer: Sniffer::new(codec),
            err: String::new(),
        })
    }

    impl Dec {
        /// Tear down `vpp`, queueing any already-evicted and free exported surface IDs for
        /// shim cache eviction and deferring still-held tokens until `release`.
        fn drop_vpp(&mut self) {
            if let Some(mut v) = self.vpp.take() {
                self.next_vpp_token = v.next_token;
                v.clear_free();
                self.evicted.append(&mut v.evicted);
                for (tok, out) in v.held.drain() {
                    if out.exported.is_some() && out.id != 0 {
                        self.retired_held.insert(tok, out.id);
                    }
                }
            }
        }

        pub fn collect_vpp_evicted(&mut self) {
            if let Some(v) = &mut self.vpp {
                self.evicted.append(&mut v.evicted);
            }
        }

        /// Drain decoder events. Returns `true` if anything made progress. `packet_pts`: the
        /// packet being decoded in microseconds (none when flushing).
        fn drain(
            &mut self,
            cb: FrameCb,
            user: *mut c_void,
            packet_pts: Option<i64>,
        ) -> Result<bool, String> {
            let mut progress = false;
            while let Some(ev) = self.dec.next_event() {
                progress = true;
                match ev {
                    DecoderEvent::FormatChanged => {
                        let mut si = self
                            .dec
                            .stream_info()
                            .ok_or("format change without stream_info")?
                            .clone();
                        validate_coded_size(si.coded_resolution)?;
                        let frames = si
                            .min_num_frames
                            .checked_add(POOL_HEADROOM)
                            .ok_or("VA-API: frame pool count overflow")?;
                        if frames > MAX_POOL_FRAMES {
                            return Err(format!(
                                "VA-API: requested {frames} decode frames exceeds limit {MAX_POOL_FRAMES}"
                            ));
                        }
                        si.min_num_frames = frames;
                        self.pool.resize(&si)?;
                    }
                    DecoderEvent::FrameReady(h) => {
                        h.sync().map_err(|e| format!("frame sync: {e}"))?;
                        // AV1 and VP9 show an earlier hidden frame again later (show_existing_frame),
                        // and cros-codecs hands out its handle with the time of the packet it was
                        // decoded in. They don't reorder: a frame is shown at the packet showing it.
                        let pts_us = match packet_pts {
                            Some(pts) if !self.reorders => pts,
                            _ => i64::try_from(h.timestamp()).unwrap_or(i64::MAX),
                        };
                        let vf = h.video_frame();
                        // The frame is the coded size, and what is shown must lie inside it:
                        // an AV1 header can name a render size larger than the frame, and
                        // H.264/HEVC streams can carry non-zero crop_left / crop_top offsets.
                        let coded = vf.resolution();
                        let raw_rect = h.visible_rect();
                        let raw_rect = if raw_rect.width == 0 || raw_rect.height == 0 {
                            Rect::from(h.display_resolution())
                        } else {
                            raw_rect
                        };
                        let crop = clamp_crop(raw_rect, coded);
                        if crop.2 == 0 || crop.3 == 0 {
                            continue;
                        }
                        let colour = (self.colour.matrix_for(crop.3), self.colour.full_range);
                        // in video memory if asked for and possible; otherwise, and from
                        // the first failure on, through system memory as below
                        let takes = vpp_takes(colour.0);
                        self.held_back = self.vpp.is_some() && !takes;
                        let vpp = self.vpp.as_mut().filter(|_| takes);
                        let exported = match vpp.map(|v| v.frame(&vf, crop, pts_us, colour)) {
                            Some(Ok(f)) => f,
                            Some(Err(e)) => {
                                self.note = e;
                                self.drop_vpp();
                                None
                            }
                            None => None,
                        };
                        if let Some(f) = exported {
                            // SAFETY: the plugin dups the fd within the call.
                            unsafe { cb(user, &f) };
                            continue;
                        }
                        let pitch = vf.get_plane_pitch();
                        let (width, height, y_stride, uv_stride) = {
                            let map = vf.map().map_err(|e| format!("frame mapping: {e}"))?;
                            let planes = map.get();
                            if planes.len() < 2 || pitch.len() < 2 {
                                return Err("frame lacks the two NV12 planes".into());
                            }
                            copy_cropped_nv12(
                                planes[0],
                                planes[1],
                                [pitch[0], pitch[1]],
                                crop,
                                &mut self.y,
                                &mut self.uv,
                            )
                        };
                        if width == 0 || height == 0 {
                            continue;
                        }
                        let (Ok(y_stride), Ok(uv_stride)) =
                            (u32::try_from(y_stride), u32::try_from(uv_stride))
                        else {
                            return Err("frame pitch exceeds u32".into());
                        };
                        let f = NscGpuFrame {
                            pts_us,
                            modifier: 0,
                            token: 0,
                            buffer_id: 0,
                            plane0: self.y.as_ptr(),
                            plane1: self.uv.as_ptr(),
                            width,
                            height,
                            kind: NSC_KIND_NV12,
                            fourcc: 0,
                            num_planes: 0,
                            fds: [-1; 4],
                            offsets: [0; 4],
                            strides: [y_stride, uv_stride, 0, 0],
                            color_matrix: h273_to_nsc_matrix(colour.0),
                            color_range: if colour.1 {
                                NSC_RANGE_FULL
                            } else {
                                NSC_RANGE_LIMITED
                            },
                            _pad: [0; 2],
                        };
                        // SAFETY: the plugin callback copies the data within the call.
                        unsafe { cb(user, &f) };
                    }
                }
            }
            Ok(progress)
        }

        pub fn decode(
            &mut self,
            data: &[u8],
            pts_us: i64,
            cb: FrameCb,
            user: *mut c_void,
        ) -> Result<(), String> {
            sniff(&mut self.sniffer, &mut self.colour, data);
            let ts = u64::try_from(pts_us).unwrap_or(0);
            let mut off = 0;
            let mut stalls = 0;
            while off < data.len() {
                let pool = &mut self.pool;
                match self.dec.decode(ts, &data[off..], &mut || pool.alloc()) {
                    Ok(0) => break, // decoder consumed nothing; don't spin forever
                    Ok(n) => {
                        off += n;
                        stalls = 0;
                    }
                    Err(DecodeError::CheckEvents | DecodeError::NotEnoughOutputBuffers(_)) => {
                        if !self.drain(cb, user, Some(pts_us))? {
                            stalls += 1;
                            if stalls > 3 {
                                return Err("VA-API: decoder is out of output frames".into());
                            }
                        }
                    }
                    Err(e) => return Err(format!("VA-API: {e}")),
                }
            }
            self.drain(cb, user, Some(pts_us)).map(|_| ())
        }

        pub fn flush(&mut self, cb: FrameCb, user: *mut c_void) -> Result<(), String> {
            self.dec.flush().map_err(|e| format!("VA-API flush: {e}"))?;
            self.drain(cb, user, None).map(|_| ())
        }

        pub fn reset(&mut self) {
            // after flush the decoder waits for a keyframe, which is exactly what the next loop starts with
            let _ = self.dec.flush();
            while self.dec.next_event().is_some() {}
        }

        /// Hand frames out in video memory from now on (or stop doing so).
        pub fn export(&mut self, on: bool) -> Result<(), String> {
            self.drop_vpp();
            self.held_back = false;
            if on {
                self.vpp = Some(Vpp::new(&self.display, self.next_vpp_token)?);
            }
            Ok(())
        }

        pub fn set_target(&mut self, width: u32, height: u32) {
            if let Some(v) = &mut self.vpp {
                v.target = (width, height);
            }
        }

        pub fn release(&mut self, token: u64) {
            if let Some(id) = self.retired_held.remove(&token) {
                self.evicted.push(id);
                return;
            }
            if let Some(v) = &mut self.vpp {
                v.release(token);
            }
        }

        /// Nobody is watching: release idle VPP surfaces/context and CPU copy buffers.
        pub fn idle(&mut self) {
            if let Some(v) = &mut self.vpp {
                v.idle();
            }
            self.y = Vec::new();
            self.uv = Vec::new();
        }

        /// Whether frames come in video memory right now, and if not, why.
        pub fn in_video_memory(&self) -> (bool, &str) {
            in_video_memory(self.vpp.is_some(), self.held_back, &self.note)
        }

        pub fn read(&self, buffer: u64, out: &mut [u8]) -> Result<(), String> {
            self.vpp
                .as_ref()
                .ok_or("frames are not in video memory")?
                .read(buffer, out)
        }
    }

    pub fn cstr(p: *const c_char) -> Option<String> {
        if p.is_null() {
            return None;
        }
        // SAFETY: the caller passes a C string.
        Some(unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
    }

    pub fn with_dec(h: *mut c_void, f: impl FnOnce(&mut Dec) -> Result<(), String>) -> i32 {
        // SAFETY: h comes from nsc_vaapi_open and hasn't been closed yet.
        let Some(d) = (unsafe { h.cast::<Dec>().as_mut() }) else {
            return -1;
        };
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(d))) {
            Ok(Ok(())) => 0,
            Ok(Err(e)) => {
                d.err = e;
                -1
            }
            Err(p) => {
                d.err = panic_error("VA-API", &*p);
                -1
            }
        }
    }

    /// Only what runs without a GPU: the headers and the plane sizes.
    #[cfg(test)]
    mod tests {
        use super::*;

        // libx264 -color_range pc -colorspace bt2020nc, SEI dropped: SPS, PPS, IDR slice
        const H264_FULL_2020: &[u8] = &[
            0x00, 0x00, 0x00, 0x01, 0x67, 0x64, 0x00, 0x0a, 0xac, 0xd9, 0x44, 0x26, 0xc0, 0x5b,
            0x81, 0x01, 0x04, 0xa0, 0x00, 0x00, 0x03, 0x00, 0x20, 0x00, 0x00, 0x06, 0x41, 0xe2,
            0x44, 0xb2, 0xc0, 0x00, 0x00, 0x00, 0x01, 0x68, 0xeb, 0xe3, 0xcb, 0x22, 0xc0, 0x00,
            0x00, 0x01, 0x65, 0x88, 0x84, 0x00, 0x6f, 0xfe, 0xbe, 0x04, 0x77, 0x3e, 0x87, 0x8c,
            0x23, 0x57, 0x5f, 0xff, 0xef, 0xc3, 0x36, 0xd7, 0x18, 0x0a, 0x22, 0xb4, 0x9a, 0x26,
            0xdc, 0x81,
        ];
        // libx264 without colour options: an SPS that names no colours
        const H264_PLAIN: &[u8] = &[
            0x00, 0x00, 0x00, 0x01, 0x67, 0x64, 0x00, 0x0a, 0xac, 0xd9, 0x44, 0x26, 0xc0, 0x44,
            0x00, 0x00, 0x03, 0x00, 0x04, 0x00, 0x00, 0x03, 0x00, 0xc8, 0x3c, 0x48, 0x96, 0x58,
            0x00, 0x00, 0x00, 0x01, 0x68, 0xeb, 0xe3, 0xcb, 0x22, 0xc0, 0x00, 0x00, 0x01, 0x65,
            0x88, 0x84, 0x00, 0x2b, 0xff, 0xfe, 0xf6, 0x73, 0x7c, 0x25, 0x72, 0x58, 0xe3, 0x79,
            0x92, 0xef, 0x1d, 0xb9, 0x69, 0xe7, 0x7a, 0xcd, 0x03, 0xe0, 0x1f, 0xe3, 0x28, 0x09,
        ];
        // libx265 -color_range pc -colorspace bt709, SEI dropped: VPS, SPS, PPS, IDR slice
        const HEVC_FULL_709: &[u8] = &[
            0x00, 0x00, 0x00, 0x01, 0x40, 0x01, 0x0c, 0x01, 0xff, 0xff, 0x01, 0x60, 0x00, 0x00,
            0x03, 0x00, 0x90, 0x00, 0x00, 0x03, 0x00, 0x00, 0x03, 0x00, 0x1e, 0x95, 0x98, 0x09,
            0x00, 0x00, 0x00, 0x01, 0x42, 0x01, 0x01, 0x01, 0x60, 0x00, 0x00, 0x03, 0x00, 0x90,
            0x00, 0x00, 0x03, 0x00, 0x00, 0x03, 0x00, 0x1e, 0xa0, 0x20, 0x81, 0x05, 0x96, 0x56,
            0x69, 0x24, 0xca, 0xf0, 0x16, 0xe0, 0x40, 0x40, 0x20, 0x80, 0x00, 0x00, 0x03, 0x00,
            0x80, 0x00, 0x00, 0x0c, 0x84, 0x00, 0x00, 0x00, 0x01, 0x44, 0x01, 0xc1, 0x72, 0xb4,
            0x22, 0x40, 0x00, 0x00, 0x01, 0x28, 0x01, 0xaf, 0x1d, 0x80, 0xf7, 0xe1, 0xde, 0x49,
            0xc0, 0xbf,
        ];
        // libvpx-vp9 -color_range pc -colorspace bt2020nc: the keyframe out of the IVF file
        const VP9_FULL_2020: &[u8] = &[
            0x82, 0x49, 0x83, 0x42, 0xb0, 0x03, 0xf0, 0x03, 0xf6, 0x00, 0x38, 0x24, 0x1c, 0x18,
            0x4a, 0x00, 0x00, 0x30, 0x60, 0x00, 0x00, 0x47, 0xe0,
        ];
        // libaom-av1 -color_range pc -colorspace bt2020nc, -f obu: temporal delimiter,
        // sequence header, frame
        const AV1_FULL_2020: &[u8] = &[
            0x12, 0x00, 0x0a, 0x0d, 0x00, 0x00, 0x00, 0x02, 0xaf, 0xff, 0x9b, 0x5f, 0x22, 0x04,
            0x04, 0x13, 0x08, 0x32, 0x0b, 0x10, 0x00, 0xc0, 0x00, 0x00, 0x02, 0x80, 0x00, 0x80,
            0x0b, 0x2e,
        ];

        const FULL_2020: Colour = Colour {
            matrix: 9,
            full_range: true,
        };

        fn colour(codec: u32, data: &[u8]) -> Option<Colour> {
            Sniffer::new(codec).unwrap().colour(data)
        }

        #[test]
        fn colours_come_from_the_stream_headers() {
            assert_eq!(colour(VA_CODEC_H264, H264_FULL_2020), Some(FULL_2020));
            assert_eq!(colour(VA_CODEC_VP9, VP9_FULL_2020), Some(FULL_2020));
            assert_eq!(colour(VA_CODEC_AV1, AV1_FULL_2020), Some(FULL_2020));
            assert_eq!(
                colour(VA_CODEC_HEVC, HEVC_FULL_709),
                Some(Colour {
                    matrix: 1,
                    full_range: true,
                })
            );
            assert_eq!(colour(VA_CODEC_H264, H264_PLAIN), Some(Colour::default()));
            assert_eq!(colour(VA_CODEC_VP8, &[0x10, 0x02, 0x00]), None);
        }

        #[test]
        fn a_packet_without_headers_keeps_the_colours() {
            let (mut sniffer, mut c) = (Sniffer::new(VA_CODEC_H264), Colour::default());
            sniff(&mut sniffer, &mut c, H264_FULL_2020);
            assert_eq!(c, FULL_2020);
            let slice = start_codes(H264_FULL_2020).last().unwrap();
            sniff(&mut sniffer, &mut c, &H264_FULL_2020[slice..]);
            sniff(&mut sniffer, &mut c, &[]);
            assert_eq!(c, FULL_2020);
            assert!(sniffer.is_some());
        }

        #[test]
        fn a_header_cut_short_is_not_an_error() {
            for (codec, data) in [
                (VA_CODEC_H264, H264_FULL_2020),
                (VA_CODEC_HEVC, HEVC_FULL_709),
                (VA_CODEC_VP9, VP9_FULL_2020),
                (VA_CODEC_AV1, AV1_FULL_2020),
            ] {
                for end in 0..data.len() {
                    let (mut sniffer, mut c) = (Sniffer::new(codec), Colour::default());
                    sniff(&mut sniffer, &mut c, &data[..end]);
                }
            }
            let (mut sniffer, mut c) = (Sniffer::new(VA_CODEC_AV1), FULL_2020);
            sniff(&mut sniffer, &mut c, &AV1_FULL_2020[..6]);
            assert!(sniffer.is_none());
            assert_eq!(c, FULL_2020);
            sniff(&mut sniffer, &mut c, AV1_FULL_2020);
            assert_eq!(c, FULL_2020);
        }

        #[test]
        fn the_matrix_is_one_the_plugin_converts_with() {
            let c = |matrix| Colour {
                matrix,
                full_range: false,
            };
            assert_eq!(c(1).matrix_for(360), MATRIX_BT709);
            assert_eq!(c(9).matrix_for(2160), MATRIX_BT2020);
            assert_eq!(c(10).matrix_for(2160), MATRIX_BT2020);
            assert_eq!(c(5).matrix_for(1080), MATRIX_BT601);
            assert_eq!(c(6).matrix_for(1080), MATRIX_BT601);
            for m in [MATRIX_UNSPECIFIED, u32::from(MATRIX_RGB), 7, 12, 255] {
                assert_eq!(c(m).matrix_for(720), MATRIX_BT709, "{m}");
                assert_eq!(c(m).matrix_for(719), MATRIX_BT601, "{m}");
            }
            assert_eq!(h273_to_nsc_matrix(MATRIX_BT601), NSC_MATRIX_BT601);
            assert_eq!(h273_to_nsc_matrix(MATRIX_BT709), NSC_MATRIX_BT709);
            assert_eq!(h273_to_nsc_matrix(MATRIX_BT2020), NSC_MATRIX_BT2020);
        }

        #[test]
        fn bt2020_frames_skip_the_video_processor() {
            let c = |matrix| Colour {
                matrix,
                full_range: false,
            };
            for m in [9, 10] {
                for h in [360, 1080, 2160] {
                    assert!(!vpp_takes(c(m).matrix_for(h)), "{m} at {h} lines");
                }
            }
            for (m, h) in [
                (1, 360),
                (1, 2160),
                (5, 1080),
                (6, 1080),
                (MATRIX_UNSPECIFIED, 720),
                (MATRIX_UNSPECIFIED, 719),
                (u32::from(MATRIX_RGB), 1080),
                (12, 480),
            ] {
                assert!(vpp_takes(c(m).matrix_for(h)), "{m} at {h} lines");
            }
        }

        #[test]
        fn the_primaries_name_the_matrix_on_both_sides() {
            for (matrix, primaries) in [
                (MATRIX_BT601, 5),
                (MATRIX_BT709, 1),
                (MATRIX_RGB, 1),
                (MATRIX_BT2020, 1),
            ] {
                for full_range in [false, true] {
                    let (input, output) = colour_properties(matrix, full_range);
                    assert_eq!(input.colour_primaries, primaries, "{matrix}");
                    assert_eq!(output.colour_primaries, primaries, "{matrix}");
                    assert_eq!(input.matrix_coefficients, matrix);
                    assert_eq!(output.matrix_coefficients, MATRIX_RGB);
                    assert_eq!(
                        input.transfer_characteristics,
                        output.transfer_characteristics
                    );
                    let range = if full_range {
                        va::VA_SOURCE_RANGE_FULL
                    } else {
                        va::VA_SOURCE_RANGE_REDUCED
                    };
                    assert_eq!(u32::from(input.color_range), range);
                    assert_eq!(u32::from(output.color_range), va::VA_SOURCE_RANGE_FULL);
                }
            }
            for m in [0, 1, 2, 5, 6, 7, 9, 10, 12, 255] {
                for h in [360, 1080] {
                    let matrix = Colour {
                        matrix: m,
                        full_range: false,
                    }
                    .matrix_for(h);
                    assert!(matches!(primaries_for(matrix), 1 | 5), "{m} at {h} lines");
                }
            }
        }

        #[test]
        fn the_note_tells_where_the_last_frame_went() {
            assert_eq!(in_video_memory(true, false, ""), (true, ""));
            let (on, why) = in_video_memory(true, true, "");
            assert!(!on);
            assert!(why.contains("BT.2020"), "{why}");
            assert_eq!(
                in_video_memory(false, false, "exporting the picture: x"),
                (false, "exporting the picture: x")
            );
            assert_eq!(in_video_memory(false, false, ""), (false, ""));
        }

        #[test]
        fn an_odd_width_fits_its_last_uv_pair() {
            assert_eq!(fit((5, 4), [5, 5], [20, 10]), (4, 4));
            assert_eq!(fit((5, 4), [6, 6], [24, 12]), (5, 4));
            assert_eq!(fit((8, 8), [8, 8], [64, 24]), (8, 6));
            assert_eq!(fit((8, 8), [8, 8], [40, 32]), (8, 5));
            assert_eq!(fit((8, 8), [0, 0], [64, 32]).0, 0);
        }

        #[test]
        fn the_plugin_reads_within_the_planes() {
            for (w, h) in (1..9).flat_map(|w| (1..9).map(move |h| (w, h))) {
                for (p0, p1) in (1..11).flat_map(|a| (1..11).map(move |b| (a, b))) {
                    for (l0, l1) in (0..90)
                        .step_by(7)
                        .flat_map(|a| (0..90).step_by(5).map(move |b| (a, b)))
                    {
                        let (fw, fh) = fit((w, h), [p0, p1], [l0, l1]);
                        if fw == 0 || fh == 0 {
                            continue;
                        }
                        let (fw, fh) = (fw as usize, fh as usize);
                        assert!(p0 * (fh - 1) + fw <= l0, "{w}x{h} {p0}/{p1} {l0}/{l1}");
                        assert!(
                            p1 * (fh.div_ceil(2) - 1) + fw.div_ceil(2) * 2 <= l1,
                            "{w}x{h} {p0}/{p1} {l0}/{l1}"
                        );
                    }
                }
            }
        }

        #[test]
        fn validate_coded_size_rejects_zero_and_oversized() {
            assert!(
                validate_coded_size(Resolution {
                    width: 0,
                    height: 16
                })
                .is_err()
            );
            assert!(
                validate_coded_size(Resolution {
                    width: 16,
                    height: 0
                })
                .is_err()
            );
            assert!(
                validate_coded_size(Resolution {
                    width: MAX_DIM + 1,
                    height: 16
                })
                .is_err()
            );
            assert!(
                validate_coded_size(Resolution {
                    width: 16,
                    height: MAX_DIM + 1
                })
                .is_err()
            );
            assert!(
                validate_coded_size(Resolution {
                    width: u32::MAX,
                    height: u32::MAX
                })
                .is_err()
            );
            assert_eq!(
                validate_coded_size(Resolution {
                    width: 1920,
                    height: 1080
                }),
                Ok((1920, 1080, 1620))
            );
            assert_eq!(
                validate_coded_size(Resolution {
                    width: 5,
                    height: 3
                }),
                Ok((6, 4, 6))
            );
            assert_eq!(
                validate_coded_size(Resolution {
                    width: MAX_DIM,
                    height: MAX_DIM
                }),
                Ok((MAX_DIM, MAX_DIM, MAX_DIM / 2 * 3))
            );
        }

        #[test]
        fn clamp_crop_keeps_rect_inside_coded_frame() {
            let coded = Resolution {
                width: 16,
                height: 16,
            };
            assert_eq!(
                clamp_crop(
                    Rect {
                        x: 2,
                        y: 4,
                        width: 10,
                        height: 8
                    },
                    coded
                ),
                (2, 4, 10, 8)
            );
            assert_eq!(
                clamp_crop(
                    Rect {
                        x: 10,
                        y: 12,
                        width: 20,
                        height: 20
                    },
                    coded
                ),
                (10, 12, 6, 4)
            );
            assert_eq!(
                clamp_crop(
                    Rect {
                        x: 16,
                        y: 0,
                        width: 4,
                        height: 4
                    },
                    coded
                ),
                (0, 0, 0, 0)
            );
        }

        #[test]
        fn copy_cropped_nv12_handles_zero_and_nonzero_origins() {
            // 8x6 coded NV12 with stride 8
            let mut src_y = vec![0u8; 8 * 6];
            for row in 0..6 {
                for col in 0..8 {
                    src_y[row * 8 + col] = (row * 10 + col) as u8;
                }
            }
            let mut src_uv = vec![0u8; 8 * 3];
            for cr in 0..3 {
                for cp in 0..4 {
                    src_uv[cr * 8 + cp * 2] = (100 + cr * 10 + cp) as u8;
                    src_uv[cr * 8 + cp * 2 + 1] = (200 + cr * 10 + cp) as u8;
                }
            }

            let (mut dy, mut duv) = (Vec::new(), Vec::new());

            // Zero origin keeps source stride and fast sequential copy.
            let (w, h, ys, uvs) =
                copy_cropped_nv12(&src_y, &src_uv, [8, 8], (0, 0, 6, 4), &mut dy, &mut duv);
            assert_eq!((w, h, ys, uvs), (6, 4, 8, 8));
            assert_eq!(dy, src_y);
            assert_eq!(duv, src_uv);

            // Non-zero origin (2, 2), size 4x4 -> tightly packed 4x4 Y and 4x2 UV.
            let (w, h, ys, uvs) =
                copy_cropped_nv12(&src_y, &src_uv, [8, 8], (2, 2, 4, 4), &mut dy, &mut duv);
            assert_eq!((w, h, ys, uvs), (4, 4, 4, 4));
            assert_eq!(
                dy,
                vec![
                    22, 23, 24, 25, // row 2
                    32, 33, 34, 35, // row 3
                    42, 43, 44, 45, // row 4
                    52, 53, 54, 55, // row 5
                ]
            );
            assert_eq!(
                duv,
                vec![
                    111, 211, 112, 212, // chroma row 1, pairs 1..3
                    121, 221, 122, 222, // chroma row 2, pairs 1..3
                ]
            );

            // Out-of-bounds crop produces empty output without panicking.
            let (w, h, _, _) =
                copy_cropped_nv12(&src_y, &src_uv, [8, 8], (20, 20, 4, 4), &mut dy, &mut duv);
            assert_eq!((w, h), (0, 0));
        }
    }
}

/// Open a VA-API decoder. Returns NULL on error, with the message in `err`.
///
/// # Safety
/// `node` is a C string; `err` is a buffer of `err_len` bytes or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nsc_vaapi_open(
    node: *const c_char,
    codec: u32,
    err: *mut c_char,
    err_len: usize,
) -> *mut c_void {
    #[cfg(target_os = "linux")]
    {
        let Some(node) = imp::cstr(node) else {
            write_err(err, err_len, "no render node");
            return std::ptr::null_mut();
        };
        match std::panic::catch_unwind(|| imp::open(&node, codec)) {
            Ok(Ok(d)) => Box::into_raw(Box::new(d)).cast(),
            Ok(Err(e)) => {
                write_err(err, err_len, &e);
                std::ptr::null_mut()
            }
            Err(p) => {
                write_err(err, err_len, &panic_error("VA-API", &*p));
                std::ptr::null_mut()
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (node, codec);
        write_err(err, err_len, "VA-API is Linux-only");
        std::ptr::null_mut()
    }
}

/// # Safety
/// `h` comes from `nsc_vaapi_open`; `data` is `len` bytes; `cb` is called synchronously.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nsc_vaapi_decode(
    h: *mut c_void,
    data: *const u8,
    len: usize,
    pts_us: i64,
    cb: FrameCb,
    user: *mut c_void,
) -> i32 {
    #[cfg(target_os = "linux")]
    {
        if data.is_null() || len == 0 {
            return 0;
        }
        // SAFETY: see the function contract.
        let bytes = unsafe { std::slice::from_raw_parts(data, len) };
        imp::with_dec(h, |d| d.decode(bytes, pts_us, cb, user))
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (h, data, len, pts_us, cb, user);
        -1
    }
}

/// # Safety
/// Same as `nsc_vaapi_decode`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nsc_vaapi_flush(h: *mut c_void, cb: FrameCb, user: *mut c_void) -> i32 {
    #[cfg(target_os = "linux")]
    {
        imp::with_dec(h, |d| d.flush(cb, user))
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (h, cb, user);
        -1
    }
}

/// # Safety
/// `h` comes from `nsc_vaapi_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nsc_vaapi_reset(h: *mut c_void) {
    #[cfg(target_os = "linux")]
    imp::with_dec(h, |d| {
        d.reset();
        Ok(())
    });
    #[cfg(not(target_os = "linux"))]
    let _ = h;
}

/// Hand frames out in video memory (as RGB dma-bufs) instead of NV12 planes in system
/// memory. Returns 0 if the GPU's video processor is there.
///
/// # Safety
/// `h` comes from `nsc_vaapi_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nsc_vaapi_export(h: *mut c_void, on: bool) -> i32 {
    #[cfg(target_os = "linux")]
    {
        imp::with_dec(h, |d| d.export(on))
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (h, on);
        -1
    }
}

/// The size frames are shown at, in pixels (0 = unknown): frames in video memory are
/// scaled down towards it.
///
/// # Safety
/// `h` comes from `nsc_vaapi_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nsc_vaapi_set_target(h: *mut c_void, width: u32, height: u32) {
    #[cfg(target_os = "linux")]
    imp::with_dec(h, |d| {
        d.set_target(width, height);
        Ok(())
    });
    #[cfg(not(target_os = "linux"))]
    let _ = (h, width, height);
}

/// The frame with this token isn't shown any more: its memory may take another frame.
///
/// # Safety
/// `h` comes from `nsc_vaapi_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nsc_vaapi_release(h: *mut c_void, token: u64) {
    #[cfg(target_os = "linux")]
    imp::with_dec(h, |d| {
        d.release(token);
        Ok(())
    });
    #[cfg(not(target_os = "linux"))]
    let _ = (h, token);
}

/// Nobody is watching: release idle VPP surfaces/context and CPU copy buffers.
///
/// # Safety
/// `h` comes from `nsc_vaapi_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nsc_vaapi_idle(h: *mut c_void) {
    #[cfg(target_os = "linux")]
    imp::with_dec(h, |d| {
        d.idle();
        Ok(())
    });
    #[cfg(not(target_os = "linux"))]
    let _ = h;
}

/// Copies the pixels of a picture that is still out (by its `buffer_id`) into `out`:
/// width * height * 4 bytes, in the byte order of its DRM format. For tests.
///
/// # Safety
/// `h` comes from `nsc_vaapi_open`; `out` is `cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nsc_vaapi_read(
    h: *mut c_void,
    buffer: u64,
    out: *mut u8,
    cap: usize,
) -> i32 {
    #[cfg(target_os = "linux")]
    {
        if out.is_null() || cap == 0 {
            return -1;
        }
        // SAFETY: see the function contract.
        let out = unsafe { std::slice::from_raw_parts_mut(out, cap) };
        imp::with_dec(h, |d| d.read(buffer, out))
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (h, buffer, out, cap);
        -1
    }
}

/// Whether frames come in video memory right now, and if not, why (`buf`, as a C string).
///
/// # Safety
/// `h` comes from `nsc_vaapi_open`; `buf` is `len` bytes or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nsc_vaapi_note(h: *mut c_void, buf: *mut c_char, len: usize) -> bool {
    guard(false, || {
        // SAFETY: see the contract.
        #[cfg(target_os = "linux")]
        if let Some(d) = unsafe { h.cast::<imp::Dec>().as_ref() } {
            let (on, why) = d.in_video_memory();
            write_err(buf, len, why);
            return on;
        }
        let _ = (h, buf, len);
        false
    })
}

/// Text of the last error. Returns its length without the NUL terminator.
///
/// # Safety
/// `h` comes from `nsc_vaapi_open`; `buf` is `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nsc_vaapi_error(h: *mut c_void, buf: *mut c_char, len: usize) -> usize {
    guard(0, || {
        // SAFETY: see the contract.
        #[cfg(target_os = "linux")]
        if let Some(d) = unsafe { h.cast::<imp::Dec>().as_ref() } {
            write_err(buf, len, &d.err);
            return d.err.len();
        }
        let _ = (h, buf, len);
        0
    })
}

/// Drain buffer IDs of destroyed/evicted DMA-BUF output surfaces so the compositor shim
/// can evict cached `EGLImage` textures immediately.
///
/// # Safety
/// `h` comes from `nsc_vaapi_open`; `out_ids` is `cap` `u64`s or NULL when `cap == 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nsc_vaapi_take_evicted(
    h: *mut c_void,
    out_ids: *mut u64,
    cap: usize,
) -> usize {
    guard(0, || {
        #[cfg(target_os = "linux")]
        // SAFETY: see the contract.
        if let Some(d) = unsafe { h.cast::<imp::Dec>().as_mut() } {
            d.collect_vpp_evicted();
            // SAFETY: caller upholds `out_ids` + `cap`.
            return unsafe { drain_evicted(&mut d.evicted, out_ids, cap) };
        }
        let _ = (h, out_ids, cap);
        0
    })
}

/// # Safety
/// `h` comes from `nsc_vaapi_open` and is closed exactly once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nsc_vaapi_close(h: *mut c_void) {
    guard((), || {
        #[cfg(target_os = "linux")]
        if !h.is_null() {
            // SAFETY: the Box from nsc_vaapi_open.
            drop(unsafe { Box::from_raw(h.cast::<imp::Dec>()) });
        }
        let _ = h;
    });
}
