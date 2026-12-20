//! AV1 on CPU: system `libdav1d.so.7` via `dlopen`.
//!
//! `libdav1d` exposes a small, stable C ABI (API major 7, dav1d 1.3+) and only depends
//! on `libc`. On Hyprland it is already mapped via `librsvg`/`hyprgraphics`, so loading
//! it lazily with `RTLD_NODELETE` costs zero extra RSS and avoids bundling `rav1d` + `nasm`.
//! Frames come out as YUV (8/10/12-bit, I400/I420/I422/I444, Identity RGB) and go through
//! [`yuv::Converter`](super::super::yuv::Converter).

use std::collections::VecDeque;
use std::ffi::{c_int, c_uint, c_void};
use std::ptr::{null, null_mut};
use std::sync::Mutex;
use std::time::Duration;

use super::CpuSkipGate;
use crate::dl::PinnedLibrary;
use crate::frame::FrameData;
use crate::media::video::pipeline::{DecodedFrame, Decoder, Packet, PipeResult};
use crate::media::video::yuv::{Chroma, ChromaPlanes, Converter, Matrix, Plane, YuvImage};

/// Explicit path override (primarily for custom builds or tests).
const ENV_PATH: &str = "NOSHARE_COVER_DAV1D";

const CANDIDATES: &[&str] = &[
    "libdav1d.so.7",
    "libdav1d.so",
    "/usr/lib/libdav1d.so.7",
    "/usr/lib64/libdav1d.so.7",
    "/usr/lib/x86_64-linux-gnu/libdav1d.so.7",
    "/usr/lib/aarch64-linux-gnu/libdav1d.so.7",
];

const DAV1D_API_MAJOR_EXPECTED: u32 = 7;
const EAGAIN: c_int = -libc::EAGAIN;

const DAV1D_PIXEL_LAYOUT_I400: c_int = 0;
const DAV1D_PIXEL_LAYOUT_I420: c_int = 1;
const DAV1D_PIXEL_LAYOUT_I422: c_int = 2;
const DAV1D_PIXEL_LAYOUT_I444: c_int = 3;

const DAV1D_MC_IDENTITY: c_int = 0;
const DAV1D_MC_BT709: c_int = 1;
const DAV1D_MC_UNKNOWN: c_int = 2;
const DAV1D_MC_BT2020_NCL: c_int = 9;

// C ABI definitions from dav1d 1.3+ (API v7: dav1d.h, data.h, picture.h, common.h, headers.h).

#[repr(C)]
struct Dav1dContext {
    _opaque: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct Dav1dPicAllocator {
    cookie: *mut c_void,
    alloc_picture_callback: *const c_void,
    release_picture_callback: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct Dav1dLogger {
    cookie: *mut c_void,
    callback: *const c_void,
}

#[repr(C)]
#[allow(dead_code)]
struct Dav1dSettings {
    n_threads: c_int,
    max_frame_delay: c_int,
    apply_grain: c_int,
    operating_point: c_int,
    all_layers: c_int,
    frame_size_limit: c_uint,
    allocator: Dav1dPicAllocator,
    logger: Dav1dLogger,
    strict_std_compliance: c_int,
    output_invisible_frames: c_int,
    inloop_filters: c_int,
    decode_frame_type: c_int,
    reserved: [u8; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct Dav1dUserData {
    data: *const u8,
    ref_: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct Dav1dDataProps {
    timestamp: i64,
    duration: i64,
    offset: i64,
    size: usize,
    user_data: Dav1dUserData,
}

impl Default for Dav1dDataProps {
    fn default() -> Self {
        Self {
            timestamp: i64::MIN,
            duration: 0,
            offset: -1,
            size: 0,
            user_data: Dav1dUserData {
                data: null(),
                ref_: null_mut(),
            },
        }
    }
}

#[repr(C)]
#[allow(dead_code)]
struct Dav1dData {
    data: *const u8,
    sz: usize,
    ref_: *mut c_void,
    m: Dav1dDataProps,
}

impl Default for Dav1dData {
    fn default() -> Self {
        Self {
            data: null(),
            sz: 0,
            ref_: null_mut(),
            m: Dav1dDataProps::default(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Dav1dPictureParameters {
    w: c_int,
    h: c_int,
    layout: c_int,
    bpc: c_int,
}

/// Prefix of `Dav1dSequenceHeader` up to `color_range`. Only read via `pic.seq_hdr`, never allocated.
#[repr(C)]
#[allow(dead_code)]
struct Dav1dSequenceHeaderPrefix {
    profile: u8,
    max_width: c_int,
    max_height: c_int,
    layout: c_int,
    pri: c_int,
    trc: c_int,
    mtrx: c_int,
    chr: c_int,
    hbd: u8,
    color_range: u8,
}

#[repr(C)]
#[allow(dead_code)]
struct Dav1dPicture {
    seq_hdr: *const Dav1dSequenceHeaderPrefix,
    frame_hdr: *const c_void,
    data: [*mut c_void; 3],
    stride: [isize; 2],
    p: Dav1dPictureParameters,
    m: Dav1dDataProps,
    /// Trailing pointers/ref fields in `Dav1dPicture` (API v7 = 19 pointer-sized words).
    _tail: [usize; 19],
}

impl Default for Dav1dPicture {
    fn default() -> Self {
        Self {
            seq_hdr: null(),
            frame_hdr: null(),
            data: [null_mut(); 3],
            stride: [0; 2],
            p: Dav1dPictureParameters::default(),
            m: Dav1dDataProps::default(),
            _tail: [0; 19],
        }
    }
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(size_of::<Dav1dSettings>() == 96 && align_of::<Dav1dSettings>() == 8);
    assert!(offset_of!(Dav1dSettings, n_threads) == 0);
    assert!(offset_of!(Dav1dSettings, max_frame_delay) == 4);
    assert!(offset_of!(Dav1dSettings, allocator) == 24);
    assert!(offset_of!(Dav1dSettings, logger) == 48);
    assert!(offset_of!(Dav1dSettings, logger) + offset_of!(Dav1dLogger, callback) == 56);
    assert!(size_of::<Dav1dDataProps>() == 48 && offset_of!(Dav1dDataProps, timestamp) == 0);
    assert!(
        size_of::<Dav1dData>() == 72
            && offset_of!(Dav1dData, sz) == 8
            && offset_of!(Dav1dData, m) == 24
    );
    assert!(size_of::<Dav1dPictureParameters>() == 16);
    assert!(
        size_of::<Dav1dPicture>() == 272
            && offset_of!(Dav1dPicture, data) == 16
            && offset_of!(Dav1dPicture, stride) == 40
            && offset_of!(Dav1dPicture, p) == 56
            && offset_of!(Dav1dPicture, m) == 72
    );
    assert!(
        offset_of!(Dav1dSequenceHeaderPrefix, mtrx) == 24
            && offset_of!(Dav1dSequenceHeaderPrefix, color_range) == 33
    );
};

type FnVersionApi = unsafe extern "C" fn() -> c_uint;
type FnDefaultSettings = unsafe extern "C" fn(*mut Dav1dSettings);
type FnOpen = unsafe extern "C" fn(*mut *mut Dav1dContext, *const Dav1dSettings) -> c_int;
type FnClose = unsafe extern "C" fn(*mut *mut Dav1dContext);
type FnDataCreate = unsafe extern "C" fn(*mut Dav1dData, usize) -> *mut u8;
type FnDataUnref = unsafe extern "C" fn(*mut Dav1dData);
type FnSendData = unsafe extern "C" fn(*mut Dav1dContext, *mut Dav1dData) -> c_int;
type FnGetPicture = unsafe extern "C" fn(*mut Dav1dContext, *mut Dav1dPicture) -> c_int;
type FnPictureUnref = unsafe extern "C" fn(*mut Dav1dPicture);
type FnFlush = unsafe extern "C" fn(*mut Dav1dContext);

struct Dav1dApi {
    _lib: PinnedLibrary,
    default_settings: FnDefaultSettings,
    open: FnOpen,
    close: FnClose,
    data_create: FnDataCreate,
    data_unref: FnDataUnref,
    send_data: FnSendData,
    get_picture: FnGetPicture,
    picture_unref: FnPictureUnref,
    flush: FnFlush,
}

// SAFETY: Dav1dApi stores only function pointers from a RTLD_NODELETE library handle.
unsafe impl Send for Dav1dApi {}
unsafe impl Sync for Dav1dApi {}

static DEFAULT_API: Mutex<Option<&'static Dav1dApi>> = Mutex::new(None);
static EXPLICIT_APIS: Mutex<Vec<(String, &'static Dav1dApi)>> = Mutex::new(Vec::new());

fn load_from_path(path: &str) -> Result<Dav1dApi, String> {
    if cfg!(not(target_pointer_width = "64")) {
        return Err("libdav1d dlopen requires a 64-bit target".into());
    }
    let lib = PinnedLibrary::open(path)?;
    // SAFETY: symbol signatures match dav1d.h / data.h / picture.h (API v7).
    unsafe {
        let version_api: FnVersionApi = lib.sym(c"dav1d_version_api")?;
        let ver = version_api();
        let major = (ver >> 16) & 0xff;
        if major != DAV1D_API_MAJOR_EXPECTED {
            return Err(format!(
                "libdav1d ABI mismatch: expected API major {DAV1D_API_MAJOR_EXPECTED}, got {major} (0x{ver:06x})"
            ));
        }
        Ok(Dav1dApi {
            default_settings: lib.sym(c"dav1d_default_settings")?,
            open: lib.sym(c"dav1d_open")?,
            close: lib.sym(c"dav1d_close")?,
            data_create: lib.sym(c"dav1d_data_create")?,
            data_unref: lib.sym(c"dav1d_data_unref")?,
            send_data: lib.sym(c"dav1d_send_data")?,
            get_picture: lib.sym(c"dav1d_get_picture")?,
            picture_unref: lib.sym(c"dav1d_picture_unref")?,
            flush: lib.sym(c"dav1d_flush")?,
            _lib: lib,
        })
    }
}

fn api() -> Result<&'static Dav1dApi, String> {
    if let Ok(explicit) = std::env::var(ENV_PATH)
        && !explicit.is_empty()
    {
        let mut cache = EXPLICIT_APIS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, cached)) = cache.iter().find(|(p, _)| p == &explicit) {
            return Ok(*cached);
        }
        let loaded = load_from_path(&explicit)
            .map_err(|e| format!("libdav1d ({ENV_PATH}={explicit}): {e}"))?;
        let leaked: &'static Dav1dApi = Box::leak(Box::new(loaded));
        cache.push((explicit, leaked));
        return Ok(leaked);
    }

    let mut guard = DEFAULT_API.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(cached) = *guard {
        return Ok(cached);
    }
    let mut last_err = String::new();
    for path in option_env!("NSC_LIB_DAV1D")
        .into_iter()
        .chain(CANDIDATES.iter().copied())
    {
        match load_from_path(path) {
            Ok(loaded) => {
                let leaked: &'static Dav1dApi = Box::leak(Box::new(loaded));
                *guard = Some(leaked);
                return Ok(leaked);
            }
            Err(e) => {
                if last_err.is_empty() {
                    last_err = format!("{path}: {e}");
                }
            }
        }
    }
    Err(format!(
        "libdav1d.so.7 not found (install dav1d or set {ENV_PATH}; {last_err})"
    ))
}

pub struct Av1Decoder {
    api: &'static Dav1dApi,
    ctx: *mut Dav1dContext,
    conv: Converter,
    skip_gate: CpuSkipGate,
}

// The dav1d context lives on the single decoder thread; it runs its own worker threads
// internally and the raw pointer never escapes.
unsafe impl Send for Av1Decoder {}

impl Av1Decoder {
    pub fn new() -> PipeResult<Self> {
        Self::with_threads(threads())
    }

    pub fn with_threads(n_threads: usize) -> PipeResult<Self> {
        let api = api()?;
        let mut s = std::mem::MaybeUninit::<Dav1dSettings>::zeroed();
        let mut ctx: *mut Dav1dContext = null_mut();
        // SAFETY: default_settings initializes Dav1dSettings; open writes ctx on success.
        let r = unsafe {
            (api.default_settings)(s.as_mut_ptr());
            let s = s.as_mut_ptr();
            // Keep worker count low so the compositor keeps CPU headroom.
            (*s).n_threads = n_threads.clamp(1, 4) as c_int;
            (*s).max_frame_delay = 1;
            // Silence default stderr logger callback inside Hyprland.
            (*s).logger.cookie = null_mut();
            (*s).logger.callback = null();
            (api.open)(&raw mut ctx, s)
        };
        if r < 0 || ctx.is_null() {
            return Err(format!("dav1d_open: {r}"));
        }
        Ok(Self {
            api,
            ctx,
            conv: Converter::default(),
            skip_gate: CpuSkipGate::default(),
        })
    }

    fn drain(&mut self, mut push: impl FnMut(DecodedFrame)) -> PipeResult<()> {
        loop {
            let mut pic = Dav1dPicture::default();
            // SAFETY: ctx is open, pic is zero-initialized with exact API v7 size.
            let r = unsafe { (self.api.get_picture)(self.ctx, &raw mut pic) };
            if r == EAGAIN {
                return Ok(());
            }
            if r < 0 {
                return Err(format!("dav1d_get_picture: {r}"));
            }
            let valid = pic.p.w > 0 && pic.p.h > 0;
            let pts = Duration::from_micros(u64::try_from(pic.m.timestamp).unwrap_or(0));
            let frame = if valid && self.skip_gate.allow(pts) {
                convert(&mut self.conv, &pic)
            } else {
                None
            };
            // SAFETY: picture came from dav1d_get_picture; release it exactly once.
            unsafe { (self.api.picture_unref)(&raw mut pic) };
            if let Some(f) = frame {
                push(f);
            }
        }
    }

    fn decode_push(
        &mut self,
        packet: &Packet,
        mut push: impl FnMut(DecodedFrame),
    ) -> PipeResult<()> {
        if packet.data.is_empty() {
            return Ok(());
        }
        let mut data = Dav1dData::default();
        // SAFETY: data_create allocates exactly packet.data.len() bytes; we copy into it.
        unsafe {
            let buf = (self.api.data_create)(&raw mut data, packet.data.len());
            if buf.is_null() {
                return Err("dav1d_data_create: out of memory".into());
            }
            std::ptr::copy_nonoverlapping(packet.data.as_ptr(), buf, packet.data.len());
        }
        data.m.timestamp = i64::try_from(packet.pts.as_micros()).unwrap_or(i64::MAX);

        let api = self.api;
        let ctx = self.ctx;
        let res = feed(
            || {
                // SAFETY: data was created above; send_data takes ownership on 0 (sz -> 0),
                // or leaves it untouched on EAGAIN / error.
                let r = unsafe { (api.send_data)(ctx, &raw mut data) };
                (r, data.sz)
            },
            || self.drain(&mut push),
        );
        // SAFETY: if unconsumed on error, release it; unref ignores empty data.
        if data.sz > 0 || !data.ref_.is_null() {
            unsafe { (self.api.data_unref)(&raw mut data) };
        }
        res
    }
}

/// Hands one packet to the decoder: `send` offers it and says how much is left (all of it
/// on EAGAIN: the decoder still holds earlier data and wants its pictures taken first),
/// `drain` takes out the pictures that are ready.
///
/// A second EAGAIN in a row means the decoder is stuck: give up the packet instead of
/// spinning the decoder thread.
fn feed(
    mut send: impl FnMut() -> (i32, usize),
    mut drain: impl FnMut() -> PipeResult<()>,
) -> PipeResult<()> {
    let mut waited = false;
    loop {
        let (r, left) = send();
        if r < 0 && r != EAGAIN {
            return Err(format!("dav1d_send_data: {r}"));
        }
        drain()?;
        if left == 0 {
            return Ok(());
        }
        if std::mem::replace(&mut waited, true) {
            return Err("dav1d_send_data: the decoder takes no more data".into());
        }
    }
}

fn threads() -> usize {
    std::thread::available_parallelism().map_or(2, |n| n.get().clamp(1, 4))
}

fn convert(conv: &mut Converter, pic: &Dav1dPicture) -> Option<DecodedFrame> {
    let (w, h) = (u32::try_from(pic.p.w).ok()?, u32::try_from(pic.p.h).ok()?);
    if w == 0 || h == 0 {
        return None;
    }
    let bpc = u32::try_from(pic.p.bpc).ok()?;
    if !(8..=16).contains(&bpc) {
        return None;
    }
    let chroma = match pic.p.layout {
        DAV1D_PIXEL_LAYOUT_I400 => Chroma::Mono,
        DAV1D_PIXEL_LAYOUT_I420 => Chroma::Sub420,
        DAV1D_PIXEL_LAYOUT_I422 => Chroma::Sub422,
        DAV1D_PIXEL_LAYOUT_I444 => Chroma::Full,
        _ => return None,
    };
    let (matrix, full_range) = if !pic.seq_hdr.is_null() {
        // SAFETY: seq_hdr is owned by the picture and valid until dav1d_picture_unref.
        let sh = unsafe { &*pic.seq_hdr };
        let m = match sh.mtrx {
            DAV1D_MC_BT709 => Matrix::Bt709,
            DAV1D_MC_BT2020_NCL => Matrix::Bt2020,
            // RGB: planes are G, B, R. Only 4:4:4 can be RGB: monochrome has no B/R, and
            // ffmpeg's "gbr" mislabel on subsampled chroma stays plain YUV.
            DAV1D_MC_IDENTITY if chroma == Chroma::Full => Matrix::Identity,
            DAV1D_MC_UNKNOWN => Matrix::guess(h),
            _ => Matrix::Bt601,
        };
        (m, sh.color_range != 0)
    } else {
        (Matrix::guess(h), false)
    };

    let bpp = if bpc > 8 { 2usize } else { 1usize };
    let (sx, sy) = match chroma {
        Chroma::Sub420 => (1, 1),
        Chroma::Sub422 => (1, 0),
        _ => (0, 0),
    };
    let ch = (h as usize).div_ceil(1 << sy);
    let cw = (w as usize).div_ceil(1 << sx);
    let ys = usize::try_from(pic.stride[0]).ok()?;
    let cs = if chroma == Chroma::Mono {
        0
    } else {
        usize::try_from(pic.stride[1]).ok()?
    };

    let plane = |i: usize, stride: usize, width: usize, rows: usize| -> Option<Plane<'_>> {
        let p = pic.data[i];
        if p.is_null() || rows == 0 {
            return None;
        }
        let row_bytes = width.checked_mul(bpp)?;
        if stride < row_bytes {
            return None;
        }
        let len = stride.checked_mul(rows - 1)?.checked_add(row_bytes)?;
        // SAFETY: dav1d guarantees at least stride*(rows-1) + width*bpp readable bytes
        // for valid plane pointers while the picture is referenced.
        Some(Plane {
            data: unsafe { std::slice::from_raw_parts(p.cast::<u8>(), len) },
            stride,
        })
    };

    let y = plane(0, ys, w as usize, h as usize)?;
    let uv = if chroma == Chroma::Mono {
        ChromaPlanes::None
    } else {
        ChromaPlanes::Planar {
            u: plane(1, cs, cw, ch)?,
            v: plane(2, cs, cw, ch)?,
        }
    };
    let img = YuvImage {
        width: w,
        height: h,
        bit_depth: bpc,
        chroma,
        matrix,
        full_range,
        y,
        uv,
    };
    let cpu = conv.convert(&img)?;
    Some(DecodedFrame {
        pts: Duration::from_micros(u64::try_from(pic.m.timestamp).unwrap_or(0)),
        data: FrameData::Cpu(cpu),
    })
}

impl Decoder for Av1Decoder {
    fn name(&self) -> &'static str {
        "libdav1d (CPU)"
    }

    fn decode(&mut self, packet: &Packet) -> PipeResult<Vec<DecodedFrame>> {
        let mut out = Vec::new();
        self.decode_push(packet, |f| out.push(f))?;
        Ok(out)
    }

    fn decode_into(&mut self, packet: &Packet, out: &mut VecDeque<DecodedFrame>) -> PipeResult<()> {
        self.decode_push(packet, |f| out.push_back(f))
    }

    fn flush(&mut self) -> PipeResult<Vec<DecodedFrame>> {
        let mut out = Vec::new();
        self.drain(|f| out.push(f))?;
        Ok(out)
    }

    fn flush_into(&mut self, out: &mut VecDeque<DecodedFrame>) -> PipeResult<()> {
        self.drain(|f| out.push_back(f))
    }

    fn reset(&mut self) {
        if !self.ctx.is_null() {
            // SAFETY: ctx is open.
            unsafe { (self.api.flush)(self.ctx) };
        }
        self.skip_gate.reset();
    }

    fn set_target(&mut self, width: u32, height: u32) {
        self.conv.set_target(width, height);
    }

    fn set_output_nv12(&mut self, enable: bool) {
        self.conv.set_output_nv12(enable);
    }

    fn set_fps_cap(&mut self, max_fps: u16, speed: f64) {
        self.skip_gate.configure(max_fps, speed);
    }

    fn handles_fps_cap(&self) -> bool {
        true
    }

    fn take_skipped(&mut self) -> Option<(u32, Duration)> {
        self.skip_gate.take_skipped()
    }

    fn idle(&mut self) {
        self.conv.idle();
    }
}

impl Drop for Av1Decoder {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            // SAFETY: closed exactly once; dav1d_close zeroes ctx.
            unsafe { (self.api.close)(&raw mut self.ctx) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::video::decode::testing;
    use crate::media::video::demux;

    /// Empty or invalid-stride pictures yield no frame and never read out of bounds.
    #[test]
    fn empty_or_bad_stride_picture_gives_no_frame() {
        let mut buf = [0u8; 64];
        let p = buf.as_mut_ptr().cast::<c_void>();
        for (w, h, s0, s1) in [
            (4, 0, 8, 4),
            (0, 4, 8, 4),
            (0, 0, 8, 4),
            (4, 4, -8, 4),
            (4, 4, 2, 4),
        ] {
            let mut pic = Dav1dPicture::default();
            pic.p.w = w;
            pic.p.h = h;
            pic.p.bpc = 8;
            pic.p.layout = DAV1D_PIXEL_LAYOUT_I420;
            pic.data = [p, p, p];
            pic.stride = [s0, s1];
            assert!(
                convert(&mut Converter::default(), &pic).is_none(),
                "{w}x{h} stride=({s0},{s1})"
            );
        }
    }

    /// The decoder still holds data, a drain empties it, and the packet goes in; a decoder
    /// that keeps saying EAGAIN is stuck, and the packet is given up instead of spinning.
    #[test]
    fn a_decoder_that_takes_nothing_does_not_spin() {
        let (mut sends, mut drains) = (0, 0);
        let r = feed(
            || {
                sends += 1;
                if sends == 1 { (EAGAIN, 100) } else { (0, 0) }
            },
            || {
                drains += 1;
                Ok(())
            },
        );
        assert_eq!((r, sends, drains), (Ok(()), 2, 2));

        let mut sends = 0;
        let r = feed(
            || {
                sends += 1;
                (EAGAIN, 100)
            },
            || Ok(()),
        );
        assert!(r.is_err(), "{r:?}");
        assert_eq!(sends, 2);

        let e = feed(|| (-libc::EINVAL, 100), || Ok(())).unwrap_err();
        assert!(e.contains(&(-libc::EINVAL).to_string()), "{e}");
        assert_eq!(feed(|| (0, 0), || Err("drain".into())), Err("drain".into()));
    }

    fn decoder() -> Option<Av1Decoder> {
        Av1Decoder::new()
            .inspect_err(|e| eprintln!("no libdav1d ({e}), skipping"))
            .ok()
    }

    /// The first picture of a clip ffmpeg makes from `source`, as BGRA; `None` (the test is
    /// skipped) without ffmpeg, the encoder, or libdav1d.
    fn first_pixel(name: &str, source: &str, args: &[&str]) -> Option<[u8; 4]> {
        let mut dec = decoder()?;
        let clip = testing::ffmpeg(name, source, args)?;
        let mut d = demux::open(clip.path()).unwrap();
        let mut frames = Vec::new();
        while let Some(p) = d.next_packet().unwrap() {
            frames.extend(dec.decode(&p).unwrap());
        }
        frames.extend(dec.flush().unwrap());
        #[allow(irrefutable_let_patterns)]
        let FrameData::Cpu(c) = &frames.first().expect("a picture").data else {
            panic!("a CPU frame")
        };
        Some(c.pixels[..4].try_into().unwrap())
    }

    fn near(px: [u8; 4], bgr: [u8; 3], by: u8) -> bool {
        px[..3].iter().zip(bgr).all(|(a, b)| a.abs_diff(b) <= by) && px[3] == 255
    }

    /// AV1 can carry RGB as matrix 0 (identity): the planes are G, B and R.
    #[test]
    fn identity_keeps_its_colour() {
        let Some(px) = first_pixel(
            "identity.mp4",
            "color=c=0x3080c0:s=32x32:r=10:d=0.3",
            &[
                "-pix_fmt",
                "gbrp",
                "-c:v",
                "libaom-av1",
                "-cpu-used",
                "8",
                "-aom-params",
                "lossless=1",
            ],
        ) else {
            return;
        };
        assert!(near(px, [0xc0, 0x80, 0x30], 2), "{px:?}");
    }

    /// Matrix 0 on subsampled chroma is no RGB (identity needs 4:4:4; ffmpeg's "gbr" mislabel
    /// writes it on plain YUV): the planes are still Y, U and V.
    #[test]
    fn identity_on_subsampled_chroma_is_yuv() {
        let Some(px) = first_pixel(
            "identity420.mp4",
            "color=c=0x3080c0:s=32x32:r=10:d=0.3",
            &[
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                "libaom-av1",
                "-cpu-used",
                "8",
                "-bsf:v",
                "av1_metadata=matrix_coefficients=0",
            ],
        ) else {
            return;
        };
        assert!(near(px, [0xc0, 0x80, 0x30], 4), "{px:?}");
    }

    /// A monochrome picture tagged with matrix 0 has no blue or red planes: it stays grey.
    #[test]
    fn identity_on_monochrome_stays_grey() {
        let Some(px) = first_pixel(
            "identity400.mp4",
            "color=c=0x404040:s=32x32:r=10:d=0.3",
            &[
                "-pix_fmt",
                "gray",
                "-c:v",
                "libaom-av1",
                "-cpu-used",
                "8",
                "-bsf:v",
                "av1_metadata=color_primaries=1:transfer_characteristics=1:matrix_coefficients=0",
            ],
        ) else {
            return;
        };
        assert!(near(px, [0x40, 0x40, 0x40], 2), "{px:?}");
    }
}
