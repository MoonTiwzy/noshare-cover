//! Universal CPU video decoder: system `libavcodec` + `libavutil` via `dlopen`.
//!
//! Handles every H.264 profile (Baseline, Main, High, High 10, High 4:2:2, High 4:4:4,
//! lossless GBRP, interlaced), HEVC (8/10/12-bit, 4:2:0/4:2:2/4:4:4, GBRP), VP8, VP9,
//! and AV1 across FFmpeg 4.4 through 9.x+ (and future releases whose runtime ABI sentinels
//! match).
//!
//! ABI safety across FFmpeg major versions:
//! - Single-handle `dlopen` (`PinnedLibrary`, `RTLD_NODELETE`): `libavcodec.so.XX` links
//!   its exact matching `libavutil.so.YY` via `DT_NEEDED`, so `dlsym` on the `libavcodec`
//!   handle resolves both libraries without ever mixing mismatched major versions.
//! - `AVCodecContext` is 100% opaque (zero struct offsets): decoders are looked up by
//!   name (`avcodec_find_decoder_by_name`), threads are configured via `av_opt_set_int`,
//!   and `demux.rs` already supplies inline Annex-B parameter sets / AV1 config OBUs so
//!   no `extradata` field access is needed.
//! - Pixel formats are dispatched via `av_get_pix_fmt_name` (cached per format ID) instead
//!   of hardcoded `AV_PIX_FMT_*` enum values that shift across major versions.
//! - `AVPacket` and `AVFrame` prefix offsets are verified at load time against a freshly
//!   allocated packet and frame (`AV_NOPTS_VALUE`, `format == -1`, color defaults); per-frame
//!   `AVFrame` color metadata is used when its major-specific offset passes verification,
//!   falling back to `av_opt_get_int` on `AVCodecContext` otherwise.
//! - Zero Rust callbacks are registered with FFmpeg so unloading the plugin is always safe.

use std::collections::VecDeque;
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::ptr::{null, null_mut};
use std::sync::Mutex;
use std::time::Duration;

use super::{CpuSkipGate, Refusals};
use crate::dl::PinnedLibrary;
use crate::frame::FrameData;
use crate::media::video::bitstream;
use crate::media::video::pipeline::{Codec, DecodedFrame, Decoder, Packet, PipeResult};
use crate::media::video::yuv::{Chroma, ChromaPlanes, Converter, Matrix, Plane, YuvImage};

/// Explicit path override (primarily for custom builds or tests).
const ENV_PATH: &str = "NOSHARE_COVER_AVCODEC";
/// Debug trace env var (when set, do not lower FFmpeg log level to quiet).
const TRACE_ENV: &str = "NOSHARE_COVER_DEBUG";

/// Sonames probed newest-first: FFmpeg 10 (.64), 9 (.63), 8 (.62), 7 (.61), 6 (.60),
/// 5 (.59), 4.4 (.58), and unversioned fallback.
const CANDIDATES: &[&str] = &[
    "libavcodec.so.64",
    "libavcodec.so.63",
    "libavcodec.so.62",
    "libavcodec.so.61",
    "libavcodec.so.60",
    "libavcodec.so.59",
    "libavcodec.so.58",
    "libavcodec.so",
];

const AV_NOPTS_VALUE: i64 = i64::MIN;
const AV_PKT_FLAG_KEY: c_int = 0x0001;
const AV_FRAME_CROP_UNALIGNED: c_int = 1;
const AV_OPT_SEARCH_CHILDREN: c_int = 1;
const AV_LOG_QUIET: c_int = -8;

const AVERROR_EAGAIN: c_int = -libc::EAGAIN;
const AVERROR_ENOMEM: c_int = -libc::ENOMEM;
const AVERROR_EINVAL: c_int = -libc::EINVAL;
const AVERROR_EOF: c_int =
    -((b'E' as c_int) | ((b'O' as c_int) << 8) | ((b'F' as c_int) << 16) | ((b' ' as c_int) << 24));

// H.273 / FFmpeg AVColorRange & AVColorSpace (permanent ABI values).
const AVCOL_RANGE_UNSPECIFIED: c_int = 0;
const AVCOL_RANGE_MPEG: c_int = 1;
const AVCOL_RANGE_JPEG: c_int = 2;

const AVCOL_SPC_RGB: c_int = 0;
const AVCOL_SPC_BT709: c_int = 1;
const AVCOL_SPC_UNSPECIFIED: c_int = 2;
const AVCOL_SPC_BT2020_NCL: c_int = 9;
const AVCOL_SPC_BT2020_CL: c_int = 10;

const AVCOL_PRI_UNSPECIFIED: c_int = 2;
const AVCOL_TRC_UNSPECIFIED: c_int = 2;

/// Keyframes refused in a row before giving up on a stream that has produced nothing.
const MAX_REFUSED_KEYFRAMES: u32 = 2;
/// Packets refused in a row before giving up when no keyframes arrive.
const MAX_REFUSED: u32 = 120;
/// Packets refused in a row after the stream has already shown pictures (below Pipeline's 4096 guard).
const MAX_REFUSED_PLAYED: u32 = 4000;

/// Stable prefix of `AVPacket` across FFmpeg 4.4..9.x (LP64).
#[repr(C)]
#[allow(dead_code)]
struct AvPacketHead {
    buf: *mut c_void,
    pts: i64,
    dts: i64,
    data: *mut u8,
    size: c_int,
    stream_index: c_int,
    flags: c_int,
}

/// Stable prefix of `AVFrame` across FFmpeg 4.4..9.x (LP64).
///
/// Even though `key_frame` was removed between `avutil` 59 and 60, 4-byte alignment
/// padding before 8-byte aligned `int64_t pts` keeps `pts` at offset 136 and `pkt_dts`
/// at offset 144 across every FFmpeg major version from 4.4 through 9.1.
#[repr(C)]
#[allow(dead_code)]
struct AvFrameHead {
    data: [*mut u8; 8],
    linesize: [c_int; 8],
    extended_data: *mut *mut u8,
    width: c_int,
    height: c_int,
    nb_samples: c_int,
    format: c_int,
    _between_fmt_and_pts: [u8; 16],
    pts: i64,
    pkt_dts: i64,
}

/// Contiguous color + `best_effort_timestamp` block inside `AVFrame` (LP64).
/// Offset depends on `avutil_major`: 320 (57..=58), 296 (59), 280 (>= 60).
#[repr(C)]
#[allow(dead_code)]
struct AvFrameColorBlock {
    color_range: c_int,
    color_primaries: c_int,
    color_trc: c_int,
    colorspace: c_int,
    chroma_location: c_int,
    _pad: c_int,
    best_effort_timestamp: i64,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    use std::mem::offset_of;
    assert!(offset_of!(AvPacketHead, buf) == 0);
    assert!(offset_of!(AvPacketHead, pts) == 8);
    assert!(offset_of!(AvPacketHead, dts) == 16);
    assert!(offset_of!(AvPacketHead, data) == 24);
    assert!(offset_of!(AvPacketHead, size) == 32);
    assert!(offset_of!(AvPacketHead, stream_index) == 36);
    assert!(offset_of!(AvPacketHead, flags) == 40);

    assert!(offset_of!(AvFrameHead, data) == 0);
    assert!(offset_of!(AvFrameHead, linesize) == 64);
    assert!(offset_of!(AvFrameHead, extended_data) == 96);
    assert!(offset_of!(AvFrameHead, width) == 104);
    assert!(offset_of!(AvFrameHead, height) == 108);
    assert!(offset_of!(AvFrameHead, nb_samples) == 112);
    assert!(offset_of!(AvFrameHead, format) == 116);
    assert!(offset_of!(AvFrameHead, pts) == 136);
    assert!(offset_of!(AvFrameHead, pkt_dts) == 144);

    assert!(offset_of!(AvFrameColorBlock, color_range) == 0);
    assert!(offset_of!(AvFrameColorBlock, color_primaries) == 4);
    assert!(offset_of!(AvFrameColorBlock, color_trc) == 8);
    assert!(offset_of!(AvFrameColorBlock, colorspace) == 12);
    assert!(offset_of!(AvFrameColorBlock, chroma_location) == 16);
    assert!(offset_of!(AvFrameColorBlock, best_effort_timestamp) == 24);
};

type FnVersion = unsafe extern "C" fn() -> c_uint;
type FnFindDecoderByName = unsafe extern "C" fn(*const c_char) -> *const c_void;
type FnAllocContext3 = unsafe extern "C" fn(*const c_void) -> *mut c_void;
type FnOpen2 = unsafe extern "C" fn(*mut c_void, *const c_void, *mut *mut c_void) -> c_int;
type FnFreeContext = unsafe extern "C" fn(*mut *mut c_void);
type FnSendPacket = unsafe extern "C" fn(*mut c_void, *const c_void) -> c_int;
type FnReceiveFrame = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
type FnFlushBuffers = unsafe extern "C" fn(*mut c_void);
type FnPacketAlloc = unsafe extern "C" fn() -> *mut c_void;
type FnPacketFree = unsafe extern "C" fn(*mut *mut c_void);
type FnNewPacket = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
type FnPacketUnref = unsafe extern "C" fn(*mut c_void);
type FnFrameAlloc = unsafe extern "C" fn() -> *mut c_void;
type FnFrameFree = unsafe extern "C" fn(*mut *mut c_void);
type FnFrameUnref = unsafe extern "C" fn(*mut c_void);
type FnFrameApplyCropping = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
type FnOptSetInt = unsafe extern "C" fn(*mut c_void, *const c_char, i64, c_int) -> c_int;
type FnOptGetInt = unsafe extern "C" fn(*mut c_void, *const c_char, c_int, *mut i64) -> c_int;
type FnGetPixFmtName = unsafe extern "C" fn(c_int) -> *const c_char;
type FnStrerror = unsafe extern "C" fn(c_int, *mut c_char, usize) -> c_int;
type FnLogSetLevel = unsafe extern "C" fn(c_int);

struct FfmpegApi {
    _lib: PinnedLibrary,
    find_decoder_by_name: FnFindDecoderByName,
    alloc_context3: FnAllocContext3,
    open2: FnOpen2,
    free_context: FnFreeContext,
    send_packet: FnSendPacket,
    receive_frame: FnReceiveFrame,
    flush_buffers: FnFlushBuffers,
    packet_alloc: FnPacketAlloc,
    packet_free: FnPacketFree,
    new_packet: FnNewPacket,
    packet_unref: FnPacketUnref,
    frame_alloc: FnFrameAlloc,
    frame_free: FnFrameFree,
    frame_unref: FnFrameUnref,
    frame_apply_cropping: Option<FnFrameApplyCropping>,
    opt_set_int: FnOptSetInt,
    opt_get_int: FnOptGetInt,
    get_pix_fmt_name: FnGetPixFmtName,
    strerror: Option<FnStrerror>,
    /// Verified byte offset of `AvFrameColorBlock` inside `AVFrame`, or `None` to read
    /// `color_range`/`colorspace` via `av_opt_get_int` on `AVCodecContext`.
    frame_color_offset: Option<usize>,
}

// SAFETY: FfmpegApi holds only function pointers from a RTLD_NODELETE library handle.
unsafe impl Send for FfmpegApi {}
unsafe impl Sync for FfmpegApi {}

impl FfmpegApi {
    fn err_text(&self, err: c_int) -> String {
        if let Some(strerror) = self.strerror {
            let mut buf = [0 as c_char; 128];
            // SAFETY: buf is valid for 128 bytes; av_strerror always NUL-terminates it.
            let r = unsafe { strerror(err, buf.as_mut_ptr(), buf.len()) };
            if r == 0 {
                // SAFETY: av_strerror NUL-terminated buf.
                let msg = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy();
                if !msg.is_empty() {
                    return msg.into_owned();
                }
            }
        }
        format!("AVERROR({err})")
    }

    fn pix_fmt_name(&self, format: c_int) -> Option<&'static str> {
        // SAFETY: av_get_pix_fmt_name returns a static NUL-terminated string or NULL.
        let p = unsafe { (self.get_pix_fmt_name)(format) };
        if p.is_null() {
            return None;
        }
        // SAFETY: static string in pinned libavutil.
        unsafe { CStr::from_ptr(p) }.to_str().ok()
    }
}

static DEFAULT_API: Mutex<Option<&'static FfmpegApi>> = Mutex::new(None);
static EXPLICIT_APIS: Mutex<Vec<(String, &'static FfmpegApi)>> = Mutex::new(Vec::new());

fn expected_color_offset(avutil_major: u32) -> Option<usize> {
    match avutil_major {
        57 | 58 => Some(320), // FFmpeg 5.x, 6.x
        59 => Some(296),      // FFmpeg 7.x
        60..=64 => Some(280), // FFmpeg 8.x, 9.x (and 10+ if unchanged)
        _ => None,            // FFmpeg 4.4 (56): use av_opt_get_int fallback
    }
}

/// Verifies `AVPacket` and `AVFrame` ABI layout on freshly allocated FFmpeg objects.
/// Returns `Ok(frame_color_offset)` when the core prefix matches, or `Err` on mismatch.
unsafe fn verify_abi(
    avutil_major: u32,
    packet_alloc: FnPacketAlloc,
    packet_free: FnPacketFree,
    frame_alloc: FnFrameAlloc,
    frame_free: FnFrameFree,
) -> Result<Option<usize>, String> {
    if !(56..=64).contains(&avutil_major) {
        return Err(format!(
            "unsupported libavutil major version {avutil_major}"
        ));
    }

    // SAFETY: caller resolved valid FFmpeg alloc/free functions.
    let mut pkt = unsafe { packet_alloc() };
    if pkt.is_null() {
        return Err("av_packet_alloc failed".into());
    }
    let pkt_ok = {
        // SAFETY: pkt was returned by av_packet_alloc() and starts with AvPacketHead.
        let p = unsafe { &*(pkt.cast::<AvPacketHead>()) };
        p.buf.is_null()
            && p.pts == AV_NOPTS_VALUE
            && p.dts == AV_NOPTS_VALUE
            && p.data.is_null()
            && p.size == 0
            && p.flags == 0
    };
    // SAFETY: freeing freshly allocated packet.
    unsafe { packet_free(&raw mut pkt) };
    if !pkt_ok {
        return Err("AVPacket ABI sentinel check failed".into());
    }

    // SAFETY: caller resolved valid FFmpeg alloc/free functions.
    let mut frame = unsafe { frame_alloc() };
    if frame.is_null() {
        return Err("av_frame_alloc failed".into());
    }
    let (head_ok, color_offset) = {
        // SAFETY: frame was returned by av_frame_alloc() and starts with AvFrameHead.
        let h = unsafe { &*(frame.cast::<AvFrameHead>()) };
        let head_ok = h.data.iter().all(|p| p.is_null())
            && h.linesize == [0; 8]
            && h.width == 0
            && h.height == 0
            && h.nb_samples == 0
            && h.format == -1
            && h.pts == AV_NOPTS_VALUE
            && h.pkt_dts == AV_NOPTS_VALUE;

        let color_offset = if head_ok {
            expected_color_offset(avutil_major).filter(|&off| {
                // SAFETY: `off` is the exact verified offset of `color_range` for `avutil_major`
                // (well inside `sizeof(AVFrame)` >= 400 bytes on LP64).
                let cb = unsafe { &*(frame.cast::<u8>().add(off).cast::<AvFrameColorBlock>()) };
                cb.color_range == AVCOL_RANGE_UNSPECIFIED
                    && cb.color_primaries == AVCOL_PRI_UNSPECIFIED
                    && cb.color_trc == AVCOL_TRC_UNSPECIFIED
                    && cb.colorspace == AVCOL_SPC_UNSPECIFIED
                    && cb.chroma_location == 0
                    && cb.best_effort_timestamp == AV_NOPTS_VALUE
            })
        } else {
            None
        };
        (head_ok, color_offset)
    };
    // SAFETY: freeing freshly allocated frame.
    unsafe { frame_free(&raw mut frame) };

    if !head_ok {
        return Err(format!(
            "AVFrame ABI sentinel check failed (avutil {avutil_major})"
        ));
    }
    Ok(color_offset)
}

fn load_from_path(path: &str) -> Result<FfmpegApi, String> {
    if cfg!(not(target_pointer_width = "64")) {
        return Err("libavcodec dlopen requires a 64-bit target".into());
    }
    let lib = PinnedLibrary::open(path)?;
    // SAFETY: all symbols resolved from the single libavcodec handle (POSIX dlsym traverses
    // its DT_NEEDED libavutil, guaranteeing matched libavcodec/libavutil major versions).
    unsafe {
        let avcodec_version: FnVersion = lib.sym(c"avcodec_version")?;
        let avcodec_major = avcodec_version() >> 16;
        if avcodec_major < 58 {
            return Err(format!(
                "unsupported libavcodec major version {avcodec_major}"
            ));
        }
        let avutil_version: FnVersion = lib.sym(c"avutil_version")?;
        let avutil_major = avutil_version() >> 16;

        let packet_alloc: FnPacketAlloc = lib.sym(c"av_packet_alloc")?;
        let packet_free: FnPacketFree = lib.sym(c"av_packet_free")?;
        let frame_alloc: FnFrameAlloc = lib.sym(c"av_frame_alloc")?;
        let frame_free: FnFrameFree = lib.sym(c"av_frame_free")?;

        let frame_color_offset = verify_abi(
            avutil_major,
            packet_alloc,
            packet_free,
            frame_alloc,
            frame_free,
        )?;

        let api = FfmpegApi {
            find_decoder_by_name: lib.sym(c"avcodec_find_decoder_by_name")?,
            alloc_context3: lib.sym(c"avcodec_alloc_context3")?,
            open2: lib.sym(c"avcodec_open2")?,
            free_context: lib.sym(c"avcodec_free_context")?,
            send_packet: lib.sym(c"avcodec_send_packet")?,
            receive_frame: lib.sym(c"avcodec_receive_frame")?,
            flush_buffers: lib.sym(c"avcodec_flush_buffers")?,
            packet_alloc,
            packet_free,
            new_packet: lib.sym(c"av_new_packet")?,
            packet_unref: lib.sym(c"av_packet_unref")?,
            frame_alloc,
            frame_free,
            frame_unref: lib.sym(c"av_frame_unref")?,
            frame_apply_cropping: lib.sym(c"av_frame_apply_cropping").ok(),
            opt_set_int: lib.sym(c"av_opt_set_int")?,
            opt_get_int: lib.sym(c"av_opt_get_int")?,
            get_pix_fmt_name: lib.sym(c"av_get_pix_fmt_name")?,
            strerror: lib.sym(c"av_strerror").ok(),
            frame_color_offset,
            _lib: lib,
        };

        // Silence FFmpeg stderr spam inside Hyprland unless tracing is enabled.
        let debug_on = std::env::var_os(TRACE_ENV).is_some_and(|v| !v.is_empty());
        if !debug_on && let Ok(log_set_level) = api._lib.sym::<FnLogSetLevel>(c"av_log_set_level") {
            log_set_level(AV_LOG_QUIET);
        }

        Ok(api)
    }
}

fn api() -> Result<&'static FfmpegApi, String> {
    if let Ok(explicit) = std::env::var(ENV_PATH)
        && !explicit.is_empty()
    {
        let mut cache = EXPLICIT_APIS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, cached)) = cache.iter().find(|(p, _)| p == &explicit) {
            return Ok(*cached);
        }
        let loaded = load_from_path(&explicit)
            .map_err(|e| format!("libavcodec ({ENV_PATH}={explicit}): {e}"))?;
        let leaked: &'static FfmpegApi = Box::leak(Box::new(loaded));
        cache.push((explicit, leaked));
        return Ok(leaked);
    }

    let mut guard = DEFAULT_API.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(cached) = *guard {
        return Ok(cached);
    }
    let mut last_err = String::new();
    for path in option_env!("NSC_LIB_AVCODEC")
        .into_iter()
        .chain(CANDIDATES.iter().copied())
    {
        match load_from_path(path) {
            Ok(loaded) => {
                let leaked: &'static FfmpegApi = Box::leak(Box::new(loaded));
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
        "libavcodec not found (install ffmpeg or set {ENV_PATH}; {last_err})"
    ))
}

/// Pure software FFmpeg decoder names for each codec (never hardware wrappers or
/// FFmpeg's hwaccel-only native `av1` decoder). `libopenh264` is listed after `h264`
/// so patent-stripped builds (e.g. Fedora `ffmpeg-free`) still decode H.264 on CPU.
fn decoder_names(codec: &Codec) -> &'static [&'static CStr] {
    match codec {
        Codec::H264 => &[c"h264", c"libopenh264"],
        Codec::Hevc => &[c"hevc"],
        Codec::Vp8 => &[c"vp8", c"libvpx"],
        Codec::Vp9 => &[c"vp9", c"libvpx-vp9"],
        Codec::Av1 => &[c"libdav1d", c"libaom-av1"],
        Codec::Other(_) => &[],
    }
}

fn decoder_label(codec: &Codec) -> &'static str {
    match codec {
        Codec::H264 => "ffmpeg H.264 (CPU)",
        Codec::Hevc => "ffmpeg HEVC (CPU)",
        Codec::Vp8 => "ffmpeg VP8 (CPU)",
        Codec::Vp9 => "ffmpeg VP9 (CPU)",
        Codec::Av1 => "ffmpeg AV1 (CPU)",
        Codec::Other(_) => "ffmpeg (CPU)",
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PixKind {
    PlanarYuv {
        chroma: Chroma,
        full_range_hint: bool,
    },
    PlanarGbr,
    Mono,
    SemiPlanarNv12,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PixLayout {
    kind: PixKind,
    /// Effective bit depth for `YuvImage` (`>> (bit_depth - 8)`).
    /// MSB-aligned semi-planar `p010le`/`p012le`/`p016le` use `16` (`>> 8`).
    bit_depth: u32,
}

fn parse_pix_fmt(name: &str) -> Option<PixLayout> {
    use Chroma::{Full, Sub420, Sub422, Sub440};
    use PixKind::{Mono, PlanarGbr, PlanarYuv, SemiPlanarNv12};

    let yuv = |chroma: Chroma, bit_depth: u32, full_range_hint: bool| {
        Some(PixLayout {
            kind: PlanarYuv {
                chroma,
                full_range_hint,
            },
            bit_depth,
        })
    };

    match name {
        "yuv420p" | "yuva420p" => yuv(Sub420, 8, false),
        "yuvj420p" => yuv(Sub420, 8, true),
        "yuv422p" | "yuva422p" => yuv(Sub422, 8, false),
        "yuvj422p" => yuv(Sub422, 8, true),
        "yuv444p" | "yuva444p" => yuv(Full, 8, false),
        "yuvj444p" => yuv(Full, 8, true),
        "yuv440p" => yuv(Sub440, 8, false),
        "yuvj440p" => yuv(Sub440, 8, true),

        "yuv420p9le" | "yuva420p9le" => yuv(Sub420, 9, false),
        "yuv420p10le" | "yuva420p10le" => yuv(Sub420, 10, false),
        "yuv420p12le" | "yuva420p12le" => yuv(Sub420, 12, false),
        "yuv420p14le" => yuv(Sub420, 14, false),
        "yuv420p16le" | "yuva420p16le" => yuv(Sub420, 16, false),

        "yuv422p9le" | "yuva422p9le" => yuv(Sub422, 9, false),
        "yuv422p10le" | "yuva422p10le" => yuv(Sub422, 10, false),
        "yuv422p12le" | "yuva422p12le" => yuv(Sub422, 12, false),
        "yuv422p14le" => yuv(Sub422, 14, false),
        "yuv422p16le" | "yuva422p16le" => yuv(Sub422, 16, false),

        "yuv444p9le" | "yuva444p9le" => yuv(Full, 9, false),
        "yuv444p10le" | "yuva444p10le" => yuv(Full, 10, false),
        "yuv444p12le" | "yuva444p12le" => yuv(Full, 12, false),
        "yuv444p14le" => yuv(Full, 14, false),
        "yuv444p16le" | "yuva444p16le" => yuv(Full, 16, false),

        "yuv440p10le" => yuv(Sub440, 10, false),
        "yuv440p12le" => yuv(Sub440, 12, false),

        "gbrp" | "gbrap" => Some(PixLayout {
            kind: PlanarGbr,
            bit_depth: 8,
        }),
        "gbrp9le" => Some(PixLayout {
            kind: PlanarGbr,
            bit_depth: 9,
        }),
        "gbrp10le" | "gbrap10le" => Some(PixLayout {
            kind: PlanarGbr,
            bit_depth: 10,
        }),
        "gbrp12le" | "gbrap12le" => Some(PixLayout {
            kind: PlanarGbr,
            bit_depth: 12,
        }),
        "gbrp14le" => Some(PixLayout {
            kind: PlanarGbr,
            bit_depth: 14,
        }),
        "gbrp16le" | "gbrap16le" => Some(PixLayout {
            kind: PlanarGbr,
            bit_depth: 16,
        }),

        "gray" | "gray8" => Some(PixLayout {
            kind: Mono,
            bit_depth: 8,
        }),
        "gray9le" => Some(PixLayout {
            kind: Mono,
            bit_depth: 9,
        }),
        "gray10le" => Some(PixLayout {
            kind: Mono,
            bit_depth: 10,
        }),
        "gray12le" => Some(PixLayout {
            kind: Mono,
            bit_depth: 12,
        }),
        "gray14le" => Some(PixLayout {
            kind: Mono,
            bit_depth: 14,
        }),
        "gray16le" => Some(PixLayout {
            kind: Mono,
            bit_depth: 16,
        }),

        "nv12" => Some(PixLayout {
            kind: SemiPlanarNv12,
            bit_depth: 8,
        }),
        "p010le" | "p012le" | "p016le" => Some(PixLayout {
            kind: SemiPlanarNv12,
            bit_depth: 16,
        }),
        _ => None,
    }
}

/// Returns `true` only when `tu` parses cleanly as AV1 OBUs and contains an
/// `OBU_FRAME_HEADER` (3) or `OBU_FRAME` (6) that is not a keyframe. Returns `false`
/// for keyframes and for corrupt/unparseable packets so corrupt keyframes flagged by
/// the container still count towards `MAX_REFUSED_KEYFRAMES`.
fn av1_has_inter_header(tu: &[u8]) -> bool {
    let mut pos = 0usize;
    let mut reduced_still = false;
    while pos < tu.len() {
        let hdr = tu[pos];
        if hdr & 0x80 != 0 {
            return false;
        }
        let obu_type = (hdr >> 3) & 0x0f;
        let has_ext = (hdr & 0x04) != 0;
        let has_size = (hdr & 0x02) != 0;
        let mut cur = pos + 1 + usize::from(has_ext);
        if cur > tu.len() {
            return false;
        }
        let (payload, next) = if has_size {
            let mut size = 0u64;
            let mut ended = false;
            for i in 0..8 {
                let Some(&b) = tu.get(cur) else {
                    return false;
                };
                cur += 1;
                size |= u64::from(b & 0x7f) << (7 * i);
                if b & 0x80 == 0 {
                    ended = true;
                    break;
                }
            }
            if !ended || size > u64::from(u32::MAX) {
                return false;
            }
            let Ok(sz) = usize::try_from(size) else {
                return false;
            };
            let Some(end) = cur.checked_add(sz) else {
                return false;
            };
            if end > tu.len() {
                return false;
            }
            (&tu[cur..end], end)
        } else {
            (&tu[cur..], tu.len())
        };
        match obu_type {
            1 => {
                if let Some(&b0) = payload.first()
                    && (b0 & 0x08) != 0
                {
                    reduced_still = true;
                }
            }
            3 | 6 => {
                if reduced_still {
                    return false;
                }
                let Some(&b0) = payload.first() else {
                    return false;
                };
                let show_existing = (b0 & 0x80) != 0;
                let frame_type = (b0 >> 5) & 0b11;
                return show_existing || frame_type != 0;
            }
            _ => {}
        }
        if next <= pos {
            return false;
        }
        pos = next;
    }
    false
}

/// Whether a refused packet was genuinely a keyframe. Containers without a sync sample
/// table (`stss`) flag every packet as a keyframe; checking the bitstream prevents
/// refused inter frames from tripping `MAX_REFUSED_KEYFRAMES` before the next real
/// keyframe arrives, while still counting corrupt/unparseable keyframes.
fn packet_is_real_keyframe(codec: &Codec, packet: &Packet) -> bool {
    if !packet.keyframe {
        return false;
    }
    match codec {
        Codec::Vp9 => match packet.data.first() {
            Some(&b0) if (b0 >> 6) == 0b10 => bitstream::vp9_is_keyframe(&packet.data),
            _ => true,
        },
        Codec::Vp8 => match packet.data.first() {
            Some(_) => bitstream::vp8_is_keyframe(&packet.data),
            None => false,
        },
        Codec::Av1 => {
            if bitstream::av1_is_keyframe(&packet.data) {
                return true;
            }
            !av1_has_inter_header(&packet.data)
        }
        Codec::H264 | Codec::Hevc | Codec::Other(_) => true,
    }
}

pub struct FfmpegDecoder {
    api: &'static FfmpegApi,
    ctx: *mut c_void,
    pkt: *mut c_void,
    frame: *mut c_void,
    codec: Codec,
    label: &'static str,
    draining: bool,
    refusals: Refusals,
    last_err: String,
    cached_fmt: Option<(c_int, PixLayout)>,
    conv: Converter,
    skip_gate: CpuSkipGate,
}

enum FrameOut {
    None,
    Skipped,
    Frame(DecodedFrame),
}

// The decoder context is owned exclusively by the single video worker thread.
unsafe impl Send for FfmpegDecoder {}

impl FfmpegDecoder {
    pub fn new(codec: &Codec) -> PipeResult<Self> {
        let threads = std::thread::available_parallelism().map_or(2, |n| n.get().clamp(1, 4));
        Self::with_threads(codec, threads)
    }

    pub fn with_threads(codec: &Codec, threads: usize) -> PipeResult<Self> {
        let names = decoder_names(codec);
        if names.is_empty() {
            return Err(format!("libavcodec does not support {codec:?}"));
        }
        let api = api()?;
        let mut found: *const c_void = null();
        for name in names {
            // SAFETY: name is a valid static CStr; function returns static AVCodec* or NULL.
            let c = unsafe { (api.find_decoder_by_name)(name.as_ptr()) };
            if !c.is_null() {
                found = c;
                break;
            }
        }
        if found.is_null() {
            let wanted: Vec<_> = names.iter().map(|n| n.to_string_lossy()).collect();
            return Err(format!(
                "libavcodec was built without software decoder {}",
                wanted.join("/")
            ));
        }

        // SAFETY: found is a valid AVCodec*; cleanup handles every failure path cleanly.
        let ctx = unsafe { (api.alloc_context3)(found) };
        if ctx.is_null() {
            return Err("avcodec_alloc_context3 failed".into());
        }
        let pkt = unsafe { (api.packet_alloc)() };
        let frame = unsafe { (api.frame_alloc)() };
        if pkt.is_null() || frame.is_null() {
            let mut c = ctx;
            let mut p = pkt;
            let mut f = frame;
            unsafe {
                if !p.is_null() {
                    (api.packet_free)(&raw mut p);
                }
                if !f.is_null() {
                    (api.frame_free)(&raw mut f);
                }
                (api.free_context)(&raw mut c);
            }
            return Err("av_packet_alloc / av_frame_alloc failed".into());
        }

        let dec = Self {
            api,
            ctx,
            pkt,
            frame,
            codec: codec.clone(),
            label: decoder_label(codec),
            draining: false,
            refusals: Refusals::default(),
            last_err: String::new(),
            cached_fmt: None,
            conv: Converter::default(),
            skip_gate: CpuSkipGate::default(),
        };

        // Cap decoder thread count (never 0/auto, which spawns up to 16 threads in Hyprland).
        let n_threads = threads.clamp(1, 4) as i64;
        // SAFETY: ctx is an initialized AVCodecContext with AVClass as first member.
        let _ = unsafe { (api.opt_set_int)(dec.ctx, c"threads".as_ptr(), n_threads, 0) };
        if matches!(codec, Codec::Av1) {
            // Cap libdav1d's extra buffered frame queue to 1 (saves RAM & latency;
            // safely ignored on libaom-av1 where the option does not exist).
            // SAFETY: ctx is an initialized AVCodecContext with AVClass as first member.
            let _ = unsafe {
                (api.opt_set_int)(
                    dec.ctx,
                    c"max_frame_delay".as_ptr(),
                    1,
                    AV_OPT_SEARCH_CHILDREN,
                )
            };
        }

        let r = unsafe { (api.open2)(dec.ctx, found, null_mut()) };
        if r < 0 {
            return Err(format!("avcodec_open2: {}", api.err_text(r)));
        }
        Ok(dec)
    }

    fn resolve_layout(&mut self, format: c_int) -> Result<PixLayout, String> {
        if let Some((id, layout)) = self.cached_fmt
            && id == format
        {
            return Ok(layout);
        }
        let Some(name) = self.api.pix_fmt_name(format) else {
            return Err(format!("{}: unknown pixel format {format}", self.label));
        };
        let Some(layout) = parse_pix_fmt(name) else {
            return Err(format!("{}: unsupported pixel format {name}", self.label));
        };
        self.cached_fmt = Some((format, layout));
        Ok(layout)
    }

    fn read_color_meta(&self, frame: *const c_void) -> (c_int, c_int, i64) {
        let (mut cr, mut spc, mut best_pts) = (
            AVCOL_RANGE_UNSPECIFIED,
            AVCOL_SPC_UNSPECIFIED,
            AV_NOPTS_VALUE,
        );
        if let Some(off) = self.api.frame_color_offset {
            // SAFETY: offset was verified at load time against freshly allocated AVFrame.
            let cb = unsafe { &*(frame.cast::<u8>().add(off).cast::<AvFrameColorBlock>()) };
            cr = cb.color_range;
            spc = cb.colorspace;
            best_pts = cb.best_effort_timestamp;
        }
        if cr == AVCOL_RANGE_UNSPECIFIED {
            let mut v = 0i64;
            // SAFETY: ctx is an initialized AVCodecContext.
            if unsafe { (self.api.opt_get_int)(self.ctx, c"color_range".as_ptr(), 0, &raw mut v) }
                == 0
                && let Ok(v) = c_int::try_from(v)
            {
                cr = v;
            }
        }
        if spc == AVCOL_SPC_UNSPECIFIED {
            let mut v = 0i64;
            // SAFETY: ctx is an initialized AVCodecContext.
            if unsafe { (self.api.opt_get_int)(self.ctx, c"colorspace".as_ptr(), 0, &raw mut v) }
                == 0
                && let Ok(v) = c_int::try_from(v)
            {
                spc = v;
            }
        }
        (cr, spc, best_pts)
    }

    fn convert_current_frame(&mut self) -> PipeResult<FrameOut> {
        if let Some(apply_crop) = self.api.frame_apply_cropping {
            // SAFETY: frame holds a freshly received video picture; unaligned crop is safe
            // because yuv.rs uses unaligned reads.
            let _ = unsafe { apply_crop(self.frame, AV_FRAME_CROP_UNALIGNED) };
        }

        // Copy the header fields out before calling resolve_layout / converter.
        // SAFETY: self.frame is a valid AVFrame returned by avcodec_receive_frame.
        let (data, linesize, width, height, format, raw_pts, raw_pkt_dts) = unsafe {
            let h = &*(self.frame.cast::<AvFrameHead>());
            (
                h.data, h.linesize, h.width, h.height, h.format, h.pts, h.pkt_dts,
            )
        };
        let (Ok(w), Ok(h)) = (u32::try_from(width), u32::try_from(height)) else {
            return Ok(FrameOut::None);
        };
        if w == 0 || h == 0 {
            return Ok(FrameOut::None);
        }

        let layout = self.resolve_layout(format)?;
        let (cr, spc, best_pts) = self.read_color_meta(self.frame);
        let pts_us = if raw_pts != AV_NOPTS_VALUE {
            raw_pts
        } else if best_pts != AV_NOPTS_VALUE {
            best_pts
        } else if raw_pkt_dts != AV_NOPTS_VALUE {
            raw_pkt_dts
        } else {
            0
        };
        let pts = Duration::from_micros(u64::try_from(pts_us).unwrap_or(0));
        if !self.skip_gate.allow(pts) {
            return Ok(FrameOut::Skipped);
        }

        let bpp = if layout.bit_depth > 8 { 2usize } else { 1usize };

        let make_plane = |idx: usize, pw: usize, rows: usize| -> Option<Plane<'_>> {
            let ptr = data[idx];
            if ptr.is_null() || rows == 0 {
                return None;
            }
            let stride = usize::try_from(linesize[idx]).ok()?;
            let row_bytes = pw.checked_mul(bpp)?;
            if stride < row_bytes {
                return None;
            }
            let len = stride.checked_mul(rows - 1)?.checked_add(row_bytes)?;
            // SAFETY: FFmpeg guarantees readable plane bytes for stride*(rows-1)+row_bytes
            // until av_frame_unref is called after convert_current_frame returns.
            Some(Plane {
                data: unsafe { std::slice::from_raw_parts(ptr, len) },
                stride,
            })
        };

        let (chroma, uv, matrix, full_range) = match layout.kind {
            PixKind::PlanarYuv {
                chroma,
                full_range_hint,
            } => {
                let (sx, sy) = match chroma {
                    Chroma::Sub420 => (1, 1),
                    Chroma::Sub422 => (1, 0),
                    Chroma::Sub440 => (0, 1),
                    Chroma::Full | Chroma::Mono => (0, 0),
                };
                let cw = (w as usize).div_ceil(1 << sx);
                let ch = (h as usize).div_ceil(1 << sy);
                let (Some(u), Some(v)) = (make_plane(1, cw, ch), make_plane(2, cw, ch)) else {
                    return Ok(FrameOut::None);
                };
                let matrix = match spc {
                    AVCOL_SPC_BT709 => Matrix::Bt709,
                    AVCOL_SPC_BT2020_NCL | AVCOL_SPC_BT2020_CL => Matrix::Bt2020,
                    AVCOL_SPC_UNSPECIFIED | AVCOL_SPC_RGB => Matrix::guess(h),
                    _ => Matrix::Bt601,
                };
                let full_range = full_range_hint || cr == AVCOL_RANGE_JPEG;
                (chroma, ChromaPlanes::Planar { u, v }, matrix, full_range)
            }
            PixKind::PlanarGbr => {
                let (Some(u), Some(v)) = (
                    make_plane(1, w as usize, h as usize),
                    make_plane(2, w as usize, h as usize),
                ) else {
                    return Ok(FrameOut::None);
                };
                // FFmpeg gbrp planes are G (0), B (1), R (2), matching yuv::Matrix::Identity.
                let full_range = cr != AVCOL_RANGE_MPEG;
                (
                    Chroma::Full,
                    ChromaPlanes::Planar { u, v },
                    Matrix::Identity,
                    full_range,
                )
            }
            PixKind::Mono => {
                let matrix = match spc {
                    AVCOL_SPC_BT709 => Matrix::Bt709,
                    AVCOL_SPC_BT2020_NCL | AVCOL_SPC_BT2020_CL => Matrix::Bt2020,
                    AVCOL_SPC_UNSPECIFIED | AVCOL_SPC_RGB => Matrix::guess(h),
                    _ => Matrix::Bt601,
                };
                let full_range = cr == AVCOL_RANGE_JPEG;
                (Chroma::Mono, ChromaPlanes::None, matrix, full_range)
            }
            PixKind::SemiPlanarNv12 => {
                let cw = (w as usize).div_ceil(2);
                let ch = (h as usize).div_ceil(2);
                let Some(uv_w) = cw.checked_mul(2) else {
                    return Ok(FrameOut::None);
                };
                let Some(uv_plane) = make_plane(1, uv_w, ch) else {
                    return Ok(FrameOut::None);
                };
                let matrix = match spc {
                    AVCOL_SPC_BT709 => Matrix::Bt709,
                    AVCOL_SPC_BT2020_NCL | AVCOL_SPC_BT2020_CL => Matrix::Bt2020,
                    AVCOL_SPC_UNSPECIFIED | AVCOL_SPC_RGB => Matrix::guess(h),
                    _ => Matrix::Bt601,
                };
                let full_range = cr == AVCOL_RANGE_JPEG;
                (
                    Chroma::Sub420,
                    ChromaPlanes::Interleaved(uv_plane),
                    matrix,
                    full_range,
                )
            }
        };

        let Some(y) = make_plane(0, w as usize, h as usize) else {
            return Ok(FrameOut::None);
        };
        let img = YuvImage {
            width: w,
            height: h,
            bit_depth: layout.bit_depth,
            chroma,
            matrix,
            full_range,
            y,
            uv,
        };
        let Some(cpu) = self.conv.convert(&img) else {
            return Ok(FrameOut::None);
        };

        Ok(FrameOut::Frame(DecodedFrame {
            pts,
            data: FrameData::Cpu(cpu),
        }))
    }

    /// Maximum consecutive `avcodec_receive_frame` errors tolerated in one drain call.
    const MAX_DRAIN_ERRORS: u32 = 32;

    /// Drains all currently available frames. Returns `(any_frame_emitted, had_receive_error)`.
    fn drain_frames(&mut self, mut push: impl FnMut(DecodedFrame)) -> PipeResult<(bool, bool)> {
        let mut any = false;
        let mut had_err = false;
        let mut errs = 0u32;
        loop {
            // SAFETY: ctx and frame are valid allocated FFmpeg structs.
            let r = unsafe { (self.api.receive_frame)(self.ctx, self.frame) };
            if r == AVERROR_EAGAIN || r == AVERROR_EOF {
                return Ok((any, had_err));
            }
            if r < 0 {
                // SAFETY: ensure frame holds no stale buffers.
                unsafe { (self.api.frame_unref)(self.frame) };
                self.last_err = self.api.err_text(r);
                if r == AVERROR_ENOMEM || r == AVERROR_EINVAL {
                    return Err(format!("{}: {}", self.label, self.last_err));
                }
                had_err = true;
                errs += 1;
                if errs >= Self::MAX_DRAIN_ERRORS {
                    return Ok((any, true));
                }
                continue;
            }
            errs = 0;
            let res = self.convert_current_frame();
            // SAFETY: always release frame references before next receive_frame or returning.
            unsafe { (self.api.frame_unref)(self.frame) };
            match res? {
                FrameOut::Frame(frame) => {
                    any = true;
                    push(frame);
                }
                FrameOut::Skipped => {
                    any = true;
                }
                FrameOut::None => {}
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
        let Ok(len) = c_int::try_from(packet.data.len()) else {
            return Ok(());
        };
        if self.draining {
            // SAFETY: reset decoder out of EOF draining mode before feeding new packets.
            unsafe { (self.api.flush_buffers)(self.ctx) };
            self.draining = false;
        }

        // SAFETY: av_new_packet allocates refcounted buffer with zeroed AV_INPUT_BUFFER_PADDING_SIZE.
        let alloc_r = unsafe { (self.api.new_packet)(self.pkt, len) };
        if alloc_r < 0 {
            return Err(format!("av_new_packet: {}", self.api.err_text(alloc_r)));
        }
        // SAFETY: av_new_packet initialized pkt->data with at least `len` writable bytes.
        unsafe {
            let p = &mut *(self.pkt.cast::<AvPacketHead>());
            if p.data.is_null() {
                (self.api.packet_unref)(self.pkt);
                return Err("av_new_packet returned null data".into());
            }
            std::ptr::copy_nonoverlapping(packet.data.as_ptr(), p.data, packet.data.len());
            p.pts = i64::try_from(packet.pts.as_micros()).unwrap_or(i64::MAX);
            p.dts = AV_NOPTS_VALUE;
            p.flags = if packet.keyframe { AV_PKT_FLAG_KEY } else { 0 };
        }

        let mut any = false;
        let mut recv_err = false;
        let mut drained_once = false;
        let sent_err = loop {
            // SAFETY: ctx is open, pkt holds valid refcounted packet data.
            let r = unsafe { (self.api.send_packet)(self.ctx, self.pkt) };
            if r == AVERROR_EAGAIN && !drained_once {
                drained_once = true;
                match self.drain_frames(&mut push) {
                    Ok((got, err)) => {
                        any |= got;
                        recv_err |= err;
                    }
                    Err(e) => {
                        // SAFETY: always release our packet reference before returning.
                        unsafe { (self.api.packet_unref)(self.pkt) };
                        return Err(e);
                    }
                }
                continue;
            }
            break r;
        };
        // SAFETY: always release our packet reference.
        unsafe { (self.api.packet_unref)(self.pkt) };

        if sent_err == AVERROR_ENOMEM || sent_err == AVERROR_EINVAL {
            return Err(format!("{}: {}", self.label, self.api.err_text(sent_err)));
        }

        let (got, err) = self.drain_frames(&mut push)?;
        any |= got;
        recv_err |= err;
        let refused = (sent_err < 0 || recv_err) && !any;
        if sent_err < 0 && !any {
            self.last_err = self.api.err_text(sent_err);
        }
        let keyframe = refused && packet_is_real_keyframe(&self.codec, packet);
        self.refusals.note(refused, keyframe, any);

        let undecodable = if self.refusals.shown() {
            self.refusals.run() >= MAX_REFUSED_PLAYED
        } else {
            self.refusals.keyframes() >= MAX_REFUSED_KEYFRAMES || self.refusals.run() >= MAX_REFUSED
        };
        if undecodable {
            return Err(format!(
                "{} can't decode this video: {}",
                self.label, self.last_err
            ));
        }
        Ok(())
    }

    fn flush_push(&mut self, mut push: impl FnMut(DecodedFrame)) -> PipeResult<()> {
        if !self.draining {
            // SAFETY: NULL packet enters draining mode in FFmpeg.
            let _ = unsafe { (self.api.send_packet)(self.ctx, null()) };
            self.draining = true;
        }
        let (any, recv_err) = self.drain_frames(&mut push)?;
        self.refusals.flushed(any);
        if recv_err && !any {
            self.refusals.note(true, false, false);
        }
        if self.refusals.blank_pass() {
            let why = if self.last_err.is_empty() {
                "no pictures"
            } else {
                &self.last_err
            };
            return Err(format!("{} can't decode this video: {why}", self.label));
        }
        Ok(())
    }
}

impl Decoder for FfmpegDecoder {
    fn name(&self) -> &'static str {
        self.label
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
        self.flush_push(|f| out.push(f))?;
        Ok(out)
    }

    fn flush_into(&mut self, out: &mut VecDeque<DecodedFrame>) -> PipeResult<()> {
        self.flush_push(|f| out.push_back(f))
    }

    fn reset(&mut self) {
        // SAFETY: ctx is open; clears internal DPB/reorder queue and exits draining mode.
        unsafe { (self.api.flush_buffers)(self.ctx) };
        self.draining = false;
        self.refusals.reset();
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

impl Drop for FfmpegDecoder {
    fn drop(&mut self) {
        // SAFETY: each object was allocated in with_threads and is freed exactly once.
        unsafe {
            if !self.frame.is_null() {
                (self.api.frame_free)(&raw mut self.frame);
            }
            if !self.pkt.is_null() {
                (self.api.packet_free)(&raw mut self.pkt);
            }
            if !self.ctx.is_null() {
                (self.api.free_context)(&raw mut self.ctx);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::video::decode::testing;
    use crate::media::video::demux;

    #[test]
    fn pixel_format_parser_covers_all_target_formats() {
        assert_eq!(
            parse_pix_fmt("yuv420p"),
            Some(PixLayout {
                kind: PixKind::PlanarYuv {
                    chroma: Chroma::Sub420,
                    full_range_hint: false
                },
                bit_depth: 8
            })
        );
        assert_eq!(
            parse_pix_fmt("yuvj420p"),
            Some(PixLayout {
                kind: PixKind::PlanarYuv {
                    chroma: Chroma::Sub420,
                    full_range_hint: true
                },
                bit_depth: 8
            })
        );
        assert_eq!(
            parse_pix_fmt("yuv420p10le"),
            Some(PixLayout {
                kind: PixKind::PlanarYuv {
                    chroma: Chroma::Sub420,
                    full_range_hint: false
                },
                bit_depth: 10
            })
        );
        assert_eq!(
            parse_pix_fmt("yuv422p10le"),
            Some(PixLayout {
                kind: PixKind::PlanarYuv {
                    chroma: Chroma::Sub422,
                    full_range_hint: false
                },
                bit_depth: 10
            })
        );
        assert_eq!(
            parse_pix_fmt("yuv444p10le"),
            Some(PixLayout {
                kind: PixKind::PlanarYuv {
                    chroma: Chroma::Full,
                    full_range_hint: false
                },
                bit_depth: 10
            })
        );
        assert_eq!(
            parse_pix_fmt("yuv440p"),
            Some(PixLayout {
                kind: PixKind::PlanarYuv {
                    chroma: Chroma::Sub440,
                    full_range_hint: false
                },
                bit_depth: 8
            })
        );
        assert_eq!(
            parse_pix_fmt("gbrp"),
            Some(PixLayout {
                kind: PixKind::PlanarGbr,
                bit_depth: 8
            })
        );
        assert_eq!(
            parse_pix_fmt("gray"),
            Some(PixLayout {
                kind: PixKind::Mono,
                bit_depth: 8
            })
        );
        // P010LE is MSB-aligned in u16 -> shift by 8 (bit_depth 16), not 2.
        assert_eq!(
            parse_pix_fmt("p010le"),
            Some(PixLayout {
                kind: PixKind::SemiPlanarNv12,
                bit_depth: 16
            })
        );
        assert_eq!(parse_pix_fmt("unknown_fmt"), None);
    }

    fn decode_clip(name: &str, source: &str, args: &[&str]) -> Option<Vec<DecodedFrame>> {
        let clip = testing::ffmpeg(name, source, args)?;
        let mut d = demux::open(clip.path()).unwrap();
        let mut dec = match FfmpegDecoder::with_threads(&d.info().codec, 2) {
            Ok(dec) => dec,
            Err(e) => {
                eprintln!("{name}: no libavcodec ({e}), skipping");
                return None;
            }
        };
        let mut frames = Vec::new();
        while let Some(p) = d.next_packet().unwrap() {
            frames.extend(dec.decode(&p).unwrap());
        }
        frames.extend(dec.flush().unwrap());
        Some(frames)
    }

    #[test]
    fn decodes_h264_high10_422_444_gbrp_and_hevc() {
        let cases: &[(&str, &[&str])] = &[
            (
                "ff_h264_hi10.mp4",
                &[
                    "-vf",
                    "scale=out_color_matrix=bt709:out_range=tv",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p10le",
                    "-bf",
                    "3",
                    "-colorspace",
                    "bt709",
                    "-color_range",
                    "tv",
                ],
            ),
            (
                "ff_h264_422.mp4",
                &["-c:v", "libx264", "-pix_fmt", "yuv422p10le"],
            ),
            (
                "ff_h264_444.mp4",
                &["-c:v", "libx264", "-pix_fmt", "yuv444p10le"],
            ),
            (
                "ff_h264_gbrp.mp4",
                &["-c:v", "libx264rgb", "-pix_fmt", "gbrp", "-qp", "0"],
            ),
            (
                "ff_hevc_10.mp4",
                &[
                    "-c:v",
                    "libx265",
                    "-x265-params",
                    "log-level=none",
                    "-pix_fmt",
                    "yuv420p10le",
                ],
            ),
        ];
        for (name, args) in cases {
            let Some(frames) = decode_clip(name, "color=c=0x3080c0:s=64x64:r=30:d=0.4", args)
            else {
                continue;
            };
            assert!(frames.len() >= 10, "{name}: got {} frames", frames.len());
            // Verify strictly non-decreasing display-order PTS (B-frame reordering).
            for pair in frames.windows(2) {
                assert!(
                    pair[1].pts > pair[0].pts,
                    "{name}: PTS out of order: {:?} -> {:?}",
                    pair[0].pts,
                    pair[1].pts
                );
            }
            #[allow(irrefutable_let_patterns)]
            let FrameData::Cpu(c) = &frames[0].data else {
                panic!("CPU frame expected")
            };
            assert_eq!((c.width, c.height), (64, 64), "{name}");
            let px = &c.pixels[..4];
            assert!(
                px[0].abs_diff(0xc0) <= 6
                    && px[1].abs_diff(0x80) <= 6
                    && px[2].abs_diff(0x30) <= 6
                    && px[3] == 255,
                "{name}: unexpected color {px:?}"
            );
        }
    }

    #[test]
    fn reset_restarts_cleanly_across_loops() {
        let Some(clip) = testing::ffmpeg(
            "ff_loop.mp4",
            "testsrc=s=64x64:r=30:d=0.4",
            &["-c:v", "libx264", "-pix_fmt", "yuv420p10le", "-bf", "3"],
        ) else {
            return;
        };
        let mut d = demux::open(clip.path()).unwrap();
        let Ok(mut dec) = FfmpegDecoder::with_threads(&d.info().codec, 2) else {
            return;
        };
        let mut counts = [0usize; 2];
        for c in &mut counts {
            while let Some(p) = d.next_packet().unwrap() {
                *c += dec.decode(&p).unwrap().len();
            }
            *c += dec.flush().unwrap().len();
            d.rewind().unwrap();
            dec.reset();
        }
        assert!(counts[0] >= 10 && counts[0] == counts[1], "{counts:?}");
    }

    #[test]
    fn nv12_output_mode_emits_nv12_frames() {
        let Some(clip) = testing::ffmpeg(
            "ff_nv12.mp4",
            "color=c=0x3080c0:s=64x64:r=30:d=0.3",
            &["-c:v", "libx264", "-pix_fmt", "yuv420p10le"],
        ) else {
            return;
        };
        let mut d = demux::open(clip.path()).unwrap();
        let Ok(mut dec) = FfmpegDecoder::with_threads(&d.info().codec, 2) else {
            return;
        };
        dec.set_output_nv12(true);
        let mut frames = Vec::new();
        while let Some(p) = d.next_packet().unwrap() {
            frames.extend(dec.decode(&p).unwrap());
        }
        frames.extend(dec.flush().unwrap());
        assert!(!frames.is_empty());
        #[allow(irrefutable_let_patterns)]
        let FrameData::Cpu(c) = &frames[0].data else {
            panic!("CPU frame expected")
        };
        assert_eq!(c.fourcc(), crate::frame::DRM_FORMAT_NV12);
        assert_eq!((c.width, c.height), (64, 64));
    }

    #[test]
    fn short_corrupt_clip_under_frame_threading_reports_error_on_flush() {
        let Ok(mut dec) = FfmpegDecoder::with_threads(&Codec::H264, 2) else {
            return;
        };
        // With threads > 1, FFmpeg queues this single corrupt keyframe in send_packet (0)
        // and surfaces AVERROR_INVALIDDATA only during receive_frame on EOF flush.
        let corrupt = Packet {
            pts: Duration::ZERO,
            keyframe: true,
            data: [&[0, 0, 0, 1, 0x65][..], &[0xaa; 64]].concat(),
        };
        let _ = dec.decode(&corrupt);
        let err = dec
            .flush()
            .expect_err("corrupt 1-packet stream must fail on flush instead of silent blank");
        assert!(err.contains("can't decode"), "{err}");
    }

    #[test]
    fn decoder_names_prefers_native_and_excludes_hwonly_av1() {
        assert_eq!(decoder_names(&Codec::H264), &[c"h264", c"libopenh264"]);
        assert_eq!(decoder_names(&Codec::Hevc), &[c"hevc"]);
        assert_eq!(decoder_names(&Codec::Vp8), &[c"vp8", c"libvpx"]);
        assert_eq!(decoder_names(&Codec::Vp9), &[c"vp9", c"libvpx-vp9"]);
        assert_eq!(decoder_names(&Codec::Av1), &[c"libdav1d", c"libaom-av1"]);
        assert!(!decoder_names(&Codec::Av1).contains(&c"av1"));
    }

    #[test]
    fn is_real_keyframe_filters_container_mislabelled_inter_frames() {
        let pkt = |keyframe: bool, data: &[u8]| Packet {
            pts: Duration::ZERO,
            keyframe,
            data: data.to_vec(),
        };

        // Container says not a keyframe -> always false.
        assert!(!packet_is_real_keyframe(&Codec::Vp9, &pkt(false, &[0x82])));
        assert!(!packet_is_real_keyframe(&Codec::Vp8, &pkt(false, &[0x00])));
        assert!(!packet_is_real_keyframe(
            &Codec::Av1,
            &pkt(false, &[0x1a, 0x01, 0x00])
        ));

        // VP9: marker=0b10 + frame_type=0 (key), frame_type=1 (inter), corrupt marker=0.
        assert!(packet_is_real_keyframe(&Codec::Vp9, &pkt(true, &[0x82])));
        assert!(!packet_is_real_keyframe(&Codec::Vp9, &pkt(true, &[0x86])));
        assert!(packet_is_real_keyframe(&Codec::Vp9, &pkt(true, &[0x00])));

        // VP8: bit 0 == 0 (key), bit 0 == 1 (inter).
        assert!(packet_is_real_keyframe(&Codec::Vp8, &pkt(true, &[0x00])));
        assert!(!packet_is_real_keyframe(&Codec::Vp8, &pkt(true, &[0x01])));

        // AV1: OBU_FRAME_HEADER (type 3, has_size=1): keyframe, inter, show_existing, corrupt.
        assert!(packet_is_real_keyframe(
            &Codec::Av1,
            &pkt(true, &[0x1a, 0x01, 0x00])
        ));
        assert!(!packet_is_real_keyframe(
            &Codec::Av1,
            &pkt(true, &[0x1a, 0x01, 0x20])
        ));
        assert!(!packet_is_real_keyframe(
            &Codec::Av1,
            &pkt(true, &[0x1a, 0x01, 0x80])
        ));
        assert!(packet_is_real_keyframe(
            &Codec::Av1,
            &pkt(true, &[0xff, 0xff])
        ));
    }

    fn first_pixel(frame: &DecodedFrame) -> [u8; 4] {
        #[allow(irrefutable_let_patterns)]
        let FrameData::Cpu(c) = &frame.data else {
            panic!("CPU frame expected")
        };
        c.pixels[..4].try_into().unwrap()
    }

    fn near(px: [u8; 4], bgr: [u8; 3], by: u8) -> bool {
        px[..3].iter().zip(bgr).all(|(a, b)| a.abs_diff(b) <= by) && px[3] == 255
    }

    fn demux_all(clip: &testing::Clip) -> (Codec, Vec<Packet>) {
        let mut d = demux::open(clip.path()).unwrap();
        let codec = d.info().codec.clone();
        let mut packets = Vec::new();
        while let Some(p) = d.next_packet().unwrap() {
            packets.push(p);
        }
        (codec, packets)
    }

    fn vpx_clip(name: &str, encoder: &str, gop: u32, frames: u32) -> Option<testing::Clip> {
        testing::ffmpeg(
            name,
            "testsrc=size=64x64:rate=30",
            &[
                "-frames:v",
                &frames.to_string(),
                "-c:v",
                encoder,
                "-g",
                &gop.to_string(),
                "-auto-alt-ref",
                "0",
                "-deadline",
                "realtime",
                "-cpu-used",
                "8",
            ],
        )
    }

    fn keyframe_indices(packets: &[Packet]) -> Vec<usize> {
        let keys: Vec<usize> = (0..packets.len())
            .filter(|&i| packets[i].keyframe)
            .collect();
        assert_eq!(keys.first(), Some(&0), "a clip starts with a keyframe");
        keys
    }

    /// AV1 can carry RGB as matrix 0 (identity): the planes are G, B and R.
    #[test]
    fn identity_keeps_its_colour() {
        let Some(frames) = decode_clip(
            "ff_av1_identity.mp4",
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
        let px = first_pixel(frames.first().expect("a picture"));
        assert!(near(px, [0xc0, 0x80, 0x30], 2), "{px:?}");
    }

    /// Matrix 0 on subsampled chroma is no RGB (identity needs 4:4:4; ffmpeg's "gbr"
    /// mislabel writes it on plain YUV): the planes are still Y, U and V.
    #[test]
    fn identity_on_subsampled_chroma_is_yuv() {
        let Some(frames) = decode_clip(
            "ff_av1_identity420.mp4",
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
        let px = first_pixel(frames.first().expect("a picture"));
        assert!(near(px, [0xc0, 0x80, 0x30], 4), "{px:?}");
    }

    /// A monochrome picture tagged with matrix 0 has no blue or red planes: it stays grey.
    #[test]
    fn identity_on_monochrome_stays_grey() {
        let Some(frames) = decode_clip(
            "ff_av1_identity400.mp4",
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
        let px = first_pixel(frames.first().expect("a picture"));
        assert!(near(px, [0x40, 0x40, 0x40], 2), "{px:?}");
    }

    /// VP9 profile 1 can carry RGB (`gbrp` / sRGB): an RGB VP9 keeps its colour.
    #[test]
    fn srgb_vp9_keeps_its_colour() {
        let Some(frames) = decode_clip(
            "ff_vp9_srgb.webm",
            "color=c=0x3080c0:s=32x32:r=10:d=0.3",
            &["-pix_fmt", "gbrp", "-c:v", "libvpx-vp9", "-lossless", "1"],
        ) else {
            return;
        };
        let px = first_pixel(frames.first().expect("a picture"));
        assert!(near(px, [0xc0, 0x80, 0x30], 2), "{px:?}");
    }

    /// Native FFmpeg `vp9` splits packed VP9 superframes internally (`vp9_superframe_split`)
    /// so a 2-frame superframe delivered in one container packet yields both pictures.
    #[test]
    fn vp9_superframe_decodes_all_frames() {
        let Some(clip) = vpx_clip("ff_vp9_sf.webm", "libvpx-vp9", 10, 2) else {
            return;
        };
        let (codec, packets) = demux_all(&clip);
        assert!(packets.len() >= 2, "need 2 frames to pack a superframe");
        let Ok(mut dec) = FfmpegDecoder::with_threads(&codec, 2) else {
            return;
        };
        let f0 = &packets[0].data;
        let f1 = &packets[1].data;
        // Superframe marker: 0b110 (marker) | 0b11 (4-byte LE sizes) | 0b001 (2 frames).
        const MARKER: u8 = 0xd9;
        let mut sf = Vec::with_capacity(f0.len() + f1.len() + 10);
        sf.extend_from_slice(f0);
        sf.extend_from_slice(f1);
        sf.push(MARKER);
        sf.extend_from_slice(&u32::try_from(f0.len()).unwrap().to_le_bytes());
        sf.extend_from_slice(&u32::try_from(f1.len()).unwrap().to_le_bytes());
        sf.push(MARKER);

        let pkt = Packet {
            pts: packets[0].pts,
            keyframe: true,
            data: sf,
        };
        let mut frames = dec.decode(&pkt).unwrap();
        frames.extend(dec.flush().unwrap());
        assert_eq!(
            frames.len(),
            2,
            "packed 2-frame VP9 superframe must emit both pictures"
        );
    }

    /// A broken inter frame in a VP9 stream does not fail playback; decoding recovers cleanly
    /// at the next keyframe through the end of the clip.
    #[test]
    fn one_broken_packet_waits_for_the_next_keyframe() {
        let Some(clip) = vpx_clip("ff_vp9_gop100.webm", "libvpx-vp9", 100, 120) else {
            return;
        };
        let (codec, mut packets) = demux_all(&clip);
        let Ok(mut dec) = FfmpegDecoder::with_threads(&codec, 1) else {
            return;
        };
        let keys = keyframe_indices(&packets);
        assert!(keys.len() >= 2 && keys[1] > 60, "{keys:?}");
        packets[10].data[0] = 0;

        let mut pts_seen = Vec::new();
        for (i, p) in packets.iter().enumerate() {
            let frames = dec
                .decode(p)
                .unwrap_or_else(|e| panic!("packet {i} failed: {e}"));
            pts_seen.extend(frames.into_iter().map(|f| f.pts));
        }
        pts_seen.extend(dec.flush().unwrap().into_iter().map(|f| f.pts));

        assert!(pts_seen.contains(&packets[9].pts));
        assert!(!pts_seen.contains(&packets[10].pts));
        assert!(pts_seen.contains(&packets[keys[1]].pts));
        assert!(pts_seen.contains(&packets.last().unwrap().pts));
    }

    /// A broken first keyframe in a container that flags every packet as a keyframe (an MP4
    /// without a sync sample table): refused inter frames after it are not counted towards
    /// `MAX_REFUSED_KEYFRAMES`, so playback starts cleanly at the next real keyframe.
    #[test]
    fn inter_frames_called_keyframes_by_the_container_are_not_counted_as_keyframes() {
        for (encoder, broken_byte) in [("libvpx-vp9", 0usize), ("libvpx", 3usize)] {
            let Some(clip) = vpx_clip(&format!("ff_allkey-{encoder}.webm"), encoder, 10, 40) else {
                continue;
            };
            let (codec, mut packets) = demux_all(&clip);
            let Ok(mut dec) = FfmpegDecoder::with_threads(&codec, 1) else {
                return;
            };
            let keys = keyframe_indices(&packets);
            assert!(keys.len() >= 2 && keys[1] >= 3, "{encoder}: {keys:?}");
            packets[0].data[broken_byte] = 0;
            for p in &mut packets {
                p.keyframe = true;
            }
            let mut pts_seen = Vec::new();
            for (i, p) in packets.iter().enumerate() {
                let frames = dec
                    .decode(p)
                    .unwrap_or_else(|e| panic!("{encoder}: packet {i} failed: {e}"));
                pts_seen.extend(frames.into_iter().map(|f| f.pts));
            }
            pts_seen.extend(dec.flush().unwrap().into_iter().map(|f| f.pts));

            assert_eq!(
                pts_seen.first(),
                Some(&packets[keys[1]].pts),
                "{encoder}: first picture must start at next real keyframe"
            );
            assert_eq!(
                pts_seen.last(),
                Some(&packets.last().unwrap().pts),
                "{encoder}: must decode through end of clip"
            );
        }
    }

    /// Once a stream has produced pictures, a run of refused packets longer than
    /// `MAX_REFUSED` still waits for the next keyframe instead of failing early.
    #[test]
    fn a_video_that_played_waits_out_a_long_gop() {
        let Some(clip) = vpx_clip("ff_vp9_long_gop.webm", "libvpx-vp9", 10, 1) else {
            return;
        };
        let (codec, packets) = demux_all(&clip);
        let Ok(mut dec) = FfmpegDecoder::with_threads(&codec, 1) else {
            return;
        };
        assert!(!dec.decode(&packets[0]).unwrap().is_empty());

        for i in 0..MAX_REFUSED + 50 {
            let bad = Packet {
                pts: Duration::from_millis(33 * u64::from(i + 1)),
                keyframe: false,
                data: vec![0; 16],
            };
            assert!(
                dec.decode(&bad).is_ok(),
                "refusal {i} after playback started must not trip MAX_REFUSED"
            );
        }

        let recovery = Packet {
            pts: Duration::from_secs(10),
            ..packets[0].clone()
        };
        let mut frames = dec.decode(&recovery).unwrap();
        frames.extend(dec.flush().unwrap());
        assert!(!frames.is_empty(), "keyframe recovery must resume playback");
    }

    /// A pass that played with a broken tail, then loops into a head with refused packets:
    /// `reset()` clears the prior pass's refusals so the two runs do not add up past
    /// `MAX_REFUSED`.
    #[test]
    fn a_broken_tail_does_not_count_against_the_next_pass() {
        let Some(clip) = testing::ffmpeg(
            "ff_h264_tail.mp4",
            "testsrc=size=64x64:rate=30:duration=1",
            &["-c:v", "libx264", "-pix_fmt", "yuv420p"],
        ) else {
            return;
        };
        let Ok(mut dec) = FfmpegDecoder::with_threads(&Codec::H264, 1) else {
            return;
        };
        let mut d = demux::open(clip.path()).unwrap();
        let mut shown = 0usize;
        while let Some(p) = d.next_packet().unwrap() {
            shown += dec.decode(&p).unwrap().len();
        }
        shown += dec.flush().unwrap().len();
        assert!(shown > 0, "the clip decodes");

        let broken = Packet {
            pts: Duration::ZERO,
            keyframe: false,
            data: [&[0, 0, 0, 1, 0x41][..], &[0x9a; 64]].concat(),
        };
        for _ in 0..MAX_REFUSED - 10 {
            assert!(dec.decode(&broken).unwrap().is_empty());
        }
        dec.flush().unwrap();
        dec.reset();
        for i in 0..MAX_REFUSED - 10 {
            let r = dec.decode(&broken);
            assert!(r.is_ok(), "packet {i} after the loop: {:?}", r.err());
        }
    }
}
