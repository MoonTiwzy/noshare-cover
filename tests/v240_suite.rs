//! CPU-safe v2.4.0 integration and regression test suite for `noshare-cover`.
//!
//! Safety invariant: EVERY test in this file runs strictly on CPU (`backend = "cpu"`,
//! `render_dev = 0`, `gpu_device = ""`) and NEVER opens `/dev/dri/renderD*` or touches
//! any live GPU/compositor.

use std::ffi::{CStr, CString, c_char, c_void};
use std::mem::{offset_of, size_of};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr::{null, null_mut};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use gif::{DisposalMethod, Encoder as GifEncoder, Frame as GifEncFrame, Repeat};
use noshare_cover::config::{
    Backend, MAX_FPS_LIMIT, PlayParams, Settings, parse_max_fps, sanitize_max_fps,
};
use noshare_cover::extra::{
    CRect, nsc_api_add_extra_rect, nsc_api_api_version, nsc_api_clear_client_rects,
    nsc_api_clear_extra_rects, nsc_api_notify_gone, nsc_api_register_client,
    nsc_api_set_gone_callback, nsc_api_set_rects, nsc_api_unregister_client,
};
use noshare_cover::ffi::{
    NSC_FRAME_CPU, NSC_FRAME_DMABUF, NSC_FRAME_NONE, NSC_FRAME_OPAQUE_FD, NscExtraRect, NscFrame,
    NscPlane, NscPlayRequest, NscSettings, nsc_begin_frame, nsc_cover_alive,
    nsc_defer_dmabuf_release, nsc_end_frame, nsc_epoch, nsc_extra_rects, nsc_gc,
    nsc_has_extra_rects, nsc_init, nsc_next_frame_us, nsc_prewarm, nsc_refuse_cpu_nv12,
    nsc_refuse_video_memory, nsc_release_deferred, nsc_resolve, nsc_set_gl_uuids,
    nsc_set_nv12_modifiers, nsc_set_settings, nsc_set_wait_first, nsc_shutdown,
    nsc_take_evicted_buffers, nsc_take_notification,
};
use noshare_cover::frame::{DRM_FORMAT_ARGB8888, DRM_FORMAT_NV12, DRM_FORMAT_XRGB8888, FrameData};
use noshare_cover::hyprctl::{NscWindowInfo, nsc_annotate_clients};
use noshare_cover::media::Source;
use noshare_cover::media::gif::GifSource;
use noshare_cover::media::still::StillSource;
use noshare_cover::notify::Notifier;

const COLOR_MATRIX_BT601: u8 = 0;
const COLOR_MATRIX_BT709: u8 = 1;
const COLOR_MATRIX_BT2020: u8 = 2;

const COLOR_RANGE_LIMITED: u8 = 0;
const COLOR_RANGE_FULL: u8 = 1;

/// Target solid RGB color encoded across synthetic clips (`0x3080c0`).
const TARGET_R: u8 = 0x30;
const TARGET_G: u8 = 0x80;
const TARGET_B: u8 = 0xc0;

/// Serializes tests that touch process-global FFI / extra-rect state.
static FFI_LOCK: Mutex<()> = Mutex::new(());

/// Fixture directory registered for process-exit cleanup (only by the owning parent).
static CLEANUP_DIR: Mutex<Option<PathBuf>> = Mutex::new(None);

extern "C" fn cleanup_fixture_dir() {
    if let Ok(mut guard) = CLEANUP_DIR.lock()
        && let Some(dir) = guard.take()
    {
        let _ = std::fs::remove_dir_all(dir);
    }
}

fn ci_strict() -> bool {
    std::env::var("NSC_CI_STRICT").as_deref() == Ok("1")
}

/// RAII guard for global FFI state: holds `FFI_LOCK`, initializes `nsc_init()`, and
/// always calls `nsc_shutdown()` on drop so panics never leak state or worker threads.
struct FfiSession {
    _lock: MutexGuard<'static, ()>,
}

impl FfiSession {
    fn start(cpu_nv12: bool) -> Self {
        let lock = FFI_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert!(nsc_init(), "nsc_init() failed");
        let sess = Self { _lock: lock };
        sess.apply_cpu_settings(cpu_nv12, true, 1.0);
        sess
    }

    fn apply_cpu_settings(&self, cpu_nv12: bool, looped: bool, speed: f64) {
        self.apply_cpu_settings_with_fps(cpu_nv12, looped, speed, 0);
    }

    fn apply_cpu_settings_with_fps(&self, cpu_nv12: bool, looped: bool, speed: f64, max_fps: u16) {
        self.apply_cpu_settings_full(cpu_nv12, looped, speed, max_fps, false, "");
    }

    fn apply_cpu_settings_full(
        &self,
        cpu_nv12: bool,
        looped: bool,
        speed: f64,
        max_fps: u16,
        optimize: bool,
        optimize_cache_dir: &str,
    ) {
        let empty = CString::new("").unwrap();
        let backend = CString::new("cpu").unwrap();
        let cache_dir = CString::new(optimize_cache_dir).unwrap();
        // SAFETY: NscSettings is repr(C) POD; zeroed initializes any padding bytes cleanly.
        let mut settings: NscSettings = unsafe { std::mem::zeroed() };
        settings.path_cover = empty.as_ptr();
        settings.looped = looped;
        settings.no_file = true;
        settings.cpu_nv12 = cpu_nv12;
        settings.optimize = u8::from(optimize);
        settings.max_fps = max_fps;
        settings.speed = speed;
        settings.backend = backend.as_ptr();
        settings.gpu_device = empty.as_ptr();
        settings.render_dev = 0;
        settings.optimize_cache_dir = cache_dir.as_ptr();
        // SAFETY: settings and its C strings outlive the call.
        unsafe { nsc_set_settings(&raw const settings) };
    }
}

impl Drop for FfiSession {
    fn drop(&mut self) {
        nsc_shutdown();
    }
}

#[derive(Debug, Clone)]
struct CapturedFrame {
    cover_id: u64,
    generation: u64,
    width: u32,
    height: u32,
    fourcc: u32,
    color_matrix: u8,
    color_range: u8,
    plane_count: u32,
    /// For BGRA: tight `width * height * 4` BGRA rows; for NV12: tight `width * height` Y rows.
    plane0: Vec<u8>,
    /// For NV12: tight `ceil(width/2)*2 * ceil(height/2)` interleaved UV rows.
    plane1: Vec<u8>,
}

impl CapturedFrame {
    fn sample_rgb(&self, x: u32, y: u32) -> [u8; 3] {
        assert!(x < self.width && y < self.height, "pixel out of bounds");
        if self.fourcc == DRM_FORMAT_NV12 {
            let y_val = self.plane0[(y * self.width + x) as usize];
            let cw = self.width.div_ceil(2);
            let uv_idx = ((y / 2) * cw + (x / 2)) as usize * 2;
            let u_val = self.plane1[uv_idx];
            let v_val = self.plane1[uv_idx + 1];
            yuv_to_rgb(y_val, u_val, v_val, self.color_matrix, self.color_range)
        } else {
            let idx = (y * self.width + x) as usize * 4;
            let b = self.plane0[idx];
            let g = self.plane0[idx + 1];
            let r = self.plane0[idx + 2];
            [r, g, b]
        }
    }

    fn sample_alpha(&self, x: u32, y: u32) -> u8 {
        assert_ne!(self.fourcc, DRM_FORMAT_NV12);
        let idx = (y * self.width + x) as usize * 4;
        self.plane0[idx + 3]
    }
}

/// Reference ITU-R BT.601 / BT.709 / BT.2020 YUV -> RGB conversion matching GLES shader math.
fn yuv_to_rgb(y: u8, u: u8, v: u8, matrix: u8, range: u8) -> [u8; 3] {
    let (kr, kb) = match matrix {
        COLOR_MATRIX_BT601 => (0.299_f64, 0.114_f64),
        COLOR_MATRIX_BT709 => (0.2126_f64, 0.0722_f64),
        COLOR_MATRIX_BT2020 => (0.2627_f64, 0.0593_f64),
        other => panic!("unexpected color_matrix tag: {other}"),
    };
    let kg = 1.0 - kr - kb;

    let (yf, uf, vf) = match range {
        COLOR_RANGE_LIMITED => (
            (f64::from(y) - 16.0) / 219.0,
            (f64::from(u) - 128.0) / 224.0,
            (f64::from(v) - 128.0) / 224.0,
        ),
        COLOR_RANGE_FULL => (
            f64::from(y) / 255.0,
            (f64::from(u) - 128.0) / 255.0,
            (f64::from(v) - 128.0) / 255.0,
        ),
        other => panic!("unexpected color_range tag: {other}"),
    };

    let r = yf + 2.0 * (1.0 - kr) * vf;
    let b = yf + 2.0 * (1.0 - kb) * uf;
    let g = yf - (2.0 * kb * (1.0 - kb) / kg) * uf - (2.0 * kr * (1.0 - kr) / kg) * vf;

    let to_u8 = |c: f64| (c.clamp(0.0, 1.0) * 255.0).round() as u8;
    [to_u8(r), to_u8(g), to_u8(b)]
}

fn assert_rgb_near(got: [u8; 3], want: [u8; 3], tol: u8, ctx: &str) {
    for (ch, (&a, &b)) in ["R", "G", "B"].iter().zip(got.iter().zip(want.iter())) {
        assert!(
            a.abs_diff(b) <= tol,
            "{ctx}: channel {ch} mismatch: got {got:#04x?} vs want {want:#04x?} (tol {tol})"
        );
    }
}

fn drain_notification() -> Option<String> {
    let mut buf = [0 as c_char; 1024];
    // SAFETY: valid writable buffer of 1024 bytes.
    let n = unsafe { nsc_take_notification(buf.as_mut_ptr(), buf.len()) };
    if n == 0 {
        return None;
    }
    // SAFETY: nsc_take_notification NUL-terminates within cap.
    let s = unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    Some(s)
}

fn copy_captured_frame(out: &NscFrame) -> CapturedFrame {
    assert_eq!(out.kind, NSC_FRAME_CPU, "expected CPU frame");
    assert!(
        !out.pixels.is_null(),
        "CPU frame must have non-null pixel pointer"
    );
    assert!(out.width > 0 && out.height > 0, "zero-sized frame");

    let w = out.width as usize;
    let h = out.height as usize;

    let (plane0, plane1) = if out.fourcc == DRM_FORMAT_NV12 {
        assert_eq!(out.plane_count, 2, "NV12 CPU frame must expose 2 planes");
        let p0 = out.planes[0];
        let p1 = out.planes[1];
        assert_eq!(p0.fd, -1, "CPU NV12 plane 0 fd must be -1");
        assert_eq!(p1.fd, -1, "CPU NV12 plane 1 fd must be -1");
        assert_eq!(p0.offset, 0, "CPU NV12 plane 0 offset must be 0");
        assert!(
            p0.stride as usize >= w,
            "NV12 Y stride {} < width {w}",
            p0.stride
        );
        let cw_bytes = w.div_ceil(2) * 2;
        let ch = h.div_ceil(2);
        assert!(
            p1.stride as usize >= cw_bytes,
            "NV12 UV stride {} < {cw_bytes}",
            p1.stride
        );
        assert!(
            p1.offset as usize >= p0.stride as usize * h,
            "NV12 UV plane overlaps Y plane"
        );
        // Compactness check: NV12 uses 1.5 B/px (even with small alignment, well below 4 B/px).
        let packed_nv12 = p1.offset as usize + p1.stride as usize * ch;
        let tight_bgra = w * h * 4;
        if w >= 16 && h >= 16 {
            assert!(
                packed_nv12 <= tight_bgra / 2,
                "NV12 payload ({packed_nv12} B) should be <= half of BGRA ({tight_bgra} B)"
            );
        }

        let mut y_buf = Vec::with_capacity(w * h);
        for row in 0..h {
            // SAFETY: pixels stays valid until nsc_end_frame; reading w bytes at row stride.
            let src = unsafe {
                std::slice::from_raw_parts(
                    out.pixels
                        .add(p0.offset as usize + row * p0.stride as usize),
                    w,
                )
            };
            y_buf.extend_from_slice(src);
        }
        let mut uv_buf = Vec::with_capacity(cw_bytes * ch);
        for row in 0..ch {
            // SAFETY: pixels stays valid until nsc_end_frame; reading cw_bytes at UV stride.
            let src = unsafe {
                std::slice::from_raw_parts(
                    out.pixels
                        .add(p1.offset as usize + row * p1.stride as usize),
                    cw_bytes,
                )
            };
            uv_buf.extend_from_slice(src);
        }
        (y_buf, uv_buf)
    } else {
        let row_bytes = w * 4;
        assert!(
            out.stride as usize >= row_bytes,
            "BGRA stride {} < {row_bytes}",
            out.stride
        );
        let mut bgra = Vec::with_capacity(row_bytes * h);
        for row in 0..h {
            // SAFETY: pixels stays valid until nsc_end_frame; reading row_bytes per row.
            let src = unsafe {
                std::slice::from_raw_parts(out.pixels.add(row * out.stride as usize), row_bytes)
            };
            bgra.extend_from_slice(src);
        }
        (bgra, Vec::new())
    };

    assert!(out.generation >= 1, "frame generation must be >= 1");

    CapturedFrame {
        cover_id: out.cover_id,
        generation: out.generation,
        width: out.width,
        height: out.height,
        fourcc: out.fourcc,
        color_matrix: out.color_matrix,
        color_range: out.color_range,
        plane_count: out.plane_count,
        plane0,
        plane1,
    }
}

/// Resolves `path` via C FFI until the first frame lands or an error notification arrives.
fn resolve_cover(
    path: &Path,
    target: (u32, u32),
    rule_loop: Option<&str>,
    timeout: Duration,
) -> Result<CapturedFrame, String> {
    resolve_cover_with_fps(path, target, rule_loop, None, timeout)
}

fn resolve_cover_with_fps(
    path: &Path,
    target: (u32, u32),
    rule_loop: Option<&str>,
    rule_fps: Option<&str>,
    timeout: Duration,
) -> Result<CapturedFrame, String> {
    let c_path = CString::new(path.to_str().expect("UTF-8 path")).unwrap();
    let c_loop = rule_loop.map(|s| CString::new(s).unwrap());
    let c_fps = rule_fps.map(|s| CString::new(s).unwrap());
    let req = NscPlayRequest {
        rule_path: c_path.as_ptr(),
        rule_speed: null(),
        rule_loop: c_loop.as_ref().map_or(null(), |c| c.as_ptr()),
        width: target.0,
        height: target.1,
        rule_fps: c_fps.as_ref().map_or(null(), |c| c.as_ptr()),
    };
    let mut out: NscFrame = unsafe { std::mem::zeroed() };
    let deadline = Instant::now() + timeout;

    loop {
        nsc_begin_frame();
        // SAFETY: req and out are valid stack pointers for the duration of nsc_resolve.
        let ok = unsafe { nsc_resolve(&raw const req, &raw mut out) };
        if ok {
            let captured = copy_captured_frame(&out);
            nsc_end_frame();
            return Ok(captured);
        }
        let cid = out.cover_id;
        nsc_end_frame();
        if cid != 0 {
            let _ = nsc_next_frame_us(cid);
        }
        if let Some(msg) = drain_notification() {
            return Err(msg);
        }
        if Instant::now() >= deadline {
            return Err(format!("timed out waiting for cover {}", path.display()));
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Shared synthetic clip set generated once per process with `ffmpeg -hwaccel none`.
struct Fixtures {
    dir: PathBuf,
}

impl Fixtures {
    fn path(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }
}

struct ClipSpec {
    name: &'static str,
    src: &'static str,
    args: &'static [&'static str],
}

const CLIP_SPECS: &[ClipSpec] = &[
    // Friend's exact H.264 failure cases (High 10, 4:2:2, 4:4:4, lossless GBR, interlaced)
    ClipSpec {
        name: "h264_high10.mp4",
        src: "color=c=0x3080c0:s=64x36:r=30:d=0.4",
        args: &[
            "-vf",
            "format=rgb24,scale=out_color_matrix=bt709:out_range=tv",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p10le",
            "-profile:v",
            "high10",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
    },
    ClipSpec {
        name: "h264_high422_8.mp4",
        src: "color=c=0x3080c0:s=64x36:r=10:d=0.3",
        args: &[
            "-vf",
            "format=rgb24,scale=out_color_matrix=bt709:out_range=tv",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv422p",
            "-profile:v",
            "high422",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
    },
    ClipSpec {
        name: "h264_high422_10.mp4",
        src: "color=c=0x3080c0:s=64x36:r=10:d=0.3",
        args: &[
            "-vf",
            "format=rgb24,scale=out_color_matrix=bt709:out_range=tv",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv422p10le",
            "-profile:v",
            "high422",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
    },
    ClipSpec {
        name: "h264_high444_8.mp4",
        src: "color=c=0x3080c0:s=64x36:r=10:d=0.3",
        args: &[
            "-vf",
            "format=rgb24,scale=out_color_matrix=bt709:out_range=tv",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv444p",
            "-profile:v",
            "high444",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
    },
    ClipSpec {
        name: "h264_high444_10.mp4",
        src: "color=c=0x3080c0:s=64x36:r=10:d=0.3",
        args: &[
            "-vf",
            "format=rgb24,scale=out_color_matrix=bt709:out_range=tv",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv444p10le",
            "-profile:v",
            "high444",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
    },
    ClipSpec {
        name: "h264_gbrp.mp4",
        src: "color=c=0x3080c0:s=64x36:r=10:d=0.3",
        args: &["-c:v", "libx264rgb", "-pix_fmt", "gbrp", "-qp", "0"],
    },
    ClipSpec {
        name: "h264_interlaced.mp4",
        src: "color=c=0x3080c0:s=64x36:r=10:d=0.4",
        args: &[
            "-vf",
            "format=rgb24,scale=out_color_matrix=bt709:out_range=tv",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-flags",
            "+ilme+ildct",
            "-x264-params",
            "tff=1",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
    },
    // Color space / range matrix
    ClipSpec {
        name: "h264_bt601_tv.mp4",
        src: "color=c=0x3080c0:s=64x36:r=10:d=0.3",
        args: &[
            "-vf",
            "format=rgb24,scale=out_color_matrix=bt601:out_range=tv",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "smpte170m",
            "-color_primaries",
            "smpte170m",
            "-color_trc",
            "smpte170m",
            "-color_range",
            "tv",
        ],
    },
    ClipSpec {
        name: "h264_bt709_tv.mp4",
        src: "color=c=0x3080c0:s=64x36:r=30:d=0.4",
        args: &[
            "-vf",
            "format=rgb24,scale=out_color_matrix=bt709:out_range=tv",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-profile:v",
            "high",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
    },
    ClipSpec {
        name: "h264_bt709_pc.mp4",
        src: "color=c=0x3080c0:s=64x36:r=10:d=0.3",
        args: &[
            "-vf",
            "format=rgb24,scale=out_color_matrix=bt709:out_range=pc",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuvj420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "pc",
        ],
    },
    ClipSpec {
        name: "h264_bt2020_tv.mp4",
        src: "color=c=0x3080c0:s=64x36:r=10:d=0.3",
        args: &[
            "-vf",
            "format=rgb24,scale=out_color_matrix=bt2020:out_range=tv",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p10le",
            "-profile:v",
            "high10",
            "-colorspace",
            "bt2020nc",
            "-color_primaries",
            "bt2020",
            "-color_trc",
            "bt2020-10",
            "-color_range",
            "tv",
        ],
    },
    ClipSpec {
        name: "h264_bt2020_pc.mp4",
        src: "color=c=0x3080c0:s=64x36:r=10:d=0.3",
        args: &[
            "-vf",
            "format=rgb24,scale=out_color_matrix=bt2020:out_range=pc",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuvj420p",
            "-colorspace",
            "bt2020nc",
            "-color_primaries",
            "bt2020",
            "-color_trc",
            "bt2020-10",
            "-color_range",
            "pc",
        ],
    },
    // Full codec matrix (HEVC, VP8, VP9 8/10-bit, AV1 8/10-bit)
    ClipSpec {
        name: "hevc_main8.mp4",
        src: "color=c=0x3080c0:s=64x36:r=10:d=0.3",
        args: &[
            "-vf",
            "format=rgb24,scale=out_color_matrix=bt709:out_range=tv",
            "-c:v",
            "libx265",
            "-pix_fmt",
            "yuv420p",
            "-x265-params",
            "log-level=error",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
    },
    ClipSpec {
        name: "hevc_main10.mp4",
        src: "color=c=0x3080c0:s=64x36:r=10:d=0.3",
        args: &[
            "-vf",
            "format=rgb24,scale=out_color_matrix=bt709:out_range=tv",
            "-c:v",
            "libx265",
            "-pix_fmt",
            "yuv420p10le",
            "-x265-params",
            "log-level=error",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
    },
    ClipSpec {
        name: "hevc_main10.mkv",
        src: "color=c=0x3080c0:s=64x36:r=10:d=0.3",
        args: &[
            "-vf",
            "format=rgb24,scale=out_color_matrix=bt709:out_range=tv",
            "-c:v",
            "libx265",
            "-pix_fmt",
            "yuv420p10le",
            "-x265-params",
            "log-level=error",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
    },
    ClipSpec {
        name: "vp8.webm",
        src: "color=c=0x3080c0:s=64x36:r=10:d=0.3",
        args: &[
            "-vf",
            "format=rgb24,scale=out_color_matrix=bt601:out_range=tv",
            "-c:v",
            "libvpx",
            "-pix_fmt",
            "yuv420p",
            "-deadline",
            "realtime",
            "-cpu-used",
            "8",
        ],
    },
    ClipSpec {
        name: "vp9_p0.webm",
        src: "color=c=0x3080c0:s=64x36:r=10:d=0.3",
        args: &[
            "-vf",
            "format=rgb24,scale=out_color_matrix=bt709:out_range=tv",
            "-c:v",
            "libvpx-vp9",
            "-pix_fmt",
            "yuv420p",
            "-deadline",
            "realtime",
            "-cpu-used",
            "8",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
    },
    ClipSpec {
        name: "vp9_p2_10.webm",
        src: "color=c=0x3080c0:s=64x36:r=10:d=0.3",
        args: &[
            "-vf",
            "format=rgb24,scale=out_color_matrix=bt709:out_range=tv",
            "-c:v",
            "libvpx-vp9",
            "-pix_fmt",
            "yuv420p10le",
            "-profile:v",
            "2",
            "-deadline",
            "realtime",
            "-cpu-used",
            "8",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
    },
    ClipSpec {
        name: "av1_main8.mp4",
        src: "color=c=0x3080c0:s=64x36:r=10:d=0.3",
        args: &[
            "-vf",
            "format=rgb24,scale=out_color_matrix=bt709:out_range=tv",
            "-c:v",
            "libaom-av1",
            "-pix_fmt",
            "yuv420p",
            "-cpu-used",
            "8",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
    },
    ClipSpec {
        name: "av1_main10.mkv",
        src: "color=c=0x3080c0:s=64x36:r=10:d=0.3",
        args: &[
            "-vf",
            "format=rgb24,scale=out_color_matrix=bt709:out_range=tv",
            "-c:v",
            "libaom-av1",
            "-pix_fmt",
            "yuv420p10le",
            "-cpu-used",
            "8",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
    },
    // Downscaling, odd dimensions, and 1-frame edge cases
    ClipSpec {
        name: "h264_high10_512x288.mp4",
        src: "color=c=0x3080c0:s=512x288:r=10:d=0.3",
        args: &[
            "-vf",
            "format=rgb24,scale=out_color_matrix=bt709:out_range=tv",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p10le",
            "-profile:v",
            "high10",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
    },
    ClipSpec {
        name: "odd_65x37_h264.mp4",
        src: "color=c=0x3080c0:s=65x37:r=10:d=0.3",
        args: &[
            "-vf",
            "format=rgb24,scale=out_color_matrix=bt709:out_range=tv",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv444p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
    },
    ClipSpec {
        name: "odd_65x37_vp9.webm",
        src: "color=c=0x3080c0:s=65x37:r=10:d=0.3",
        args: &[
            "-vf",
            "format=rgb24,scale=out_color_matrix=bt709:out_range=tv",
            "-c:v",
            "libvpx-vp9",
            "-pix_fmt",
            "yuv420p",
            "-deadline",
            "realtime",
            "-cpu-used",
            "8",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
    },
    ClipSpec {
        name: "odd_3x3_vp9.webm",
        src: "color=c=0x3080c0:s=3x3:r=10:d=0.3",
        args: &[
            "-vf",
            "format=rgb24,scale=out_color_matrix=bt709:out_range=tv",
            "-c:v",
            "libvpx-vp9",
            "-pix_fmt",
            "yuv420p",
            "-deadline",
            "realtime",
            "-cpu-used",
            "8",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
    },
    ClipSpec {
        name: "odd_1x1_vp9.webm",
        src: "color=c=0x3080c0:s=1x1:r=10:d=0.3",
        args: &[
            "-vf",
            "format=rgb24,scale=out_color_matrix=bt709:out_range=tv",
            "-c:v",
            "libvpx-vp9",
            "-pix_fmt",
            "yuv420p",
            "-deadline",
            "realtime",
            "-cpu-used",
            "8",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
    },
    ClipSpec {
        name: "oneframe.mp4",
        src: "color=c=0x3080c0:s=64x36:r=10",
        args: &[
            "-frames:v",
            "1",
            "-vf",
            "format=rgb24,scale=out_color_matrix=bt709:out_range=tv",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
    },
    ClipSpec {
        name: "h264_60fps.mp4",
        src: "testsrc2=s=64x36:r=60:d=0.6",
        args: &[
            "-vf",
            "format=rgb24,scale=out_color_matrix=bt709:out_range=tv",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-profile:v",
            "high",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
    },
    ClipSpec {
        name: "oneframe.webm",
        src: "color=c=0x3080c0:s=64x36:r=10",
        args: &[
            "-frames:v",
            "1",
            "-vf",
            "format=rgb24,scale=out_color_matrix=bt709:out_range=tv",
            "-c:v",
            "libvpx-vp9",
            "-pix_fmt",
            "yuv420p",
            "-deadline",
            "realtime",
            "-cpu-used",
            "8",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
        ],
    },
];

fn fixtures() -> Option<&'static Fixtures> {
    static CACHE: OnceLock<Option<Fixtures>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            if let Some(existing) = std::env::var_os("NSC_SUBPROC_FIXTURES") {
                return Some(Fixtures {
                    dir: PathBuf::from(existing),
                });
            }

            let probe = Command::new("ffmpeg").arg("-version").output();
            if !probe.is_ok_and(|o| o.status.success()) {
                if ci_strict() {
                    panic!("NSC_CI_STRICT=1 but ffmpeg is not installed or failed to run");
                }
                eprintln!("v240_suite: ffmpeg unavailable - skipping synthetic codec tests");
                return None;
            }

            let dir = std::env::temp_dir().join(format!("nsc-v240-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create fixture temp dir");

            if let Ok(mut guard) = CLEANUP_DIR.lock() {
                *guard = Some(dir.clone());
                // SAFETY: cleanup_fixture_dir is a valid extern "C" fn with no unwinding.
                unsafe { libc::atexit(cleanup_fixture_dir) };
            }

            let errors: Mutex<Vec<String>> = Mutex::new(Vec::new());
            std::thread::scope(|s| {
                for spec in CLIP_SPECS {
                    let dir = &dir;
                    let errors = &errors;
                    s.spawn(move || {
                        let out_path = dir.join(spec.name);
                        let res = Command::new("ffmpeg")
                            .args([
                                "-hide_banner",
                                "-loglevel",
                                "error",
                                "-y",
                                "-hwaccel",
                                "none",
                                "-f",
                                "lavfi",
                                "-i",
                                spec.src,
                            ])
                            .args(spec.args)
                            .arg(&out_path)
                            .output();
                        match res {
                            Ok(o) if o.status.success() => {}
                            Ok(o) => {
                                errors.lock().unwrap().push(format!(
                                    "{}: {}",
                                    spec.name,
                                    String::from_utf8_lossy(&o.stderr).trim()
                                ));
                            }
                            Err(e) => {
                                errors.lock().unwrap().push(format!("{}: {e}", spec.name));
                            }
                        }
                    });
                }
            });

            let errs = errors.into_inner().unwrap();
            if !errs.is_empty() {
                if ci_strict() {
                    panic!(
                        "NSC_CI_STRICT=1 fixture generation failed: {}",
                        errs.join("; ")
                    );
                }
                eprintln!(
                    "v240_suite: some encoders unavailable ({}); continuing with available clips",
                    errs.join("; ")
                );
            }

            Some(Fixtures { dir })
        })
        .as_ref()
}

fn require_clip(fx: &Fixtures, name: &str) -> Option<PathBuf> {
    let p = fx.path(name);
    if p.exists() {
        Some(p)
    } else if ci_strict() {
        panic!("NSC_CI_STRICT=1 but synthetic clip {name} was not generated");
    } else {
        eprintln!("v240_suite: clip {name} missing (encoder unavailable) - skipping");
        None
    }
}

/// Minimal IEEE CRC-32 for constructing valid PNG test fixtures with zero crate dependencies.
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn adler32(bytes: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let (mut s1, mut s2) = (1u32, 0u32);
    for &b in bytes {
        s1 = (s1 + u32::from(b)) % MOD;
        s2 = (s2 + s1) % MOD;
    }
    (s2 << 16) | s1
}

fn png_chunk(tag: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + data.len());
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(data);
    let crc = crc32(&out[4..]);
    out.extend_from_slice(&crc.to_be_bytes());
    out
}

fn zlib_stored(raw: &[u8]) -> Vec<u8> {
    assert!(raw.len() <= u16::MAX as usize);
    let mut out = Vec::with_capacity(raw.len() + 11);
    out.extend_from_slice(&[0x78, 0x01]); // valid zlib header (CM=8, CINFO=7, FCHECK=1)
    out.push(0x01); // BFINAL=1, BTYPE=00 (stored)
    let len = raw.len() as u16;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&(!len).to_le_bytes());
    out.extend_from_slice(raw);
    out.extend_from_slice(&adler32(raw).to_be_bytes());
    out
}

/// Builds a valid uncompressed PNG (color_type: 2=RGB, 6=RGBA) or header-only bomb PNG.
fn build_png(width: u32, height: u32, color_type: u8, raw_scanlines: &[u8]) -> Vec<u8> {
    let mut png = vec![137, 80, 78, 71, 13, 10, 26, 10];
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(color_type);
    ihdr.extend_from_slice(&[0, 0, 0]);
    png.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
    png.extend_from_slice(&png_chunk(b"IDAT", &zlib_stored(raw_scanlines)));
    png.extend_from_slice(&png_chunk(b"IEND", &[]));
    png
}

/// Valid 2x2 single-frame GIF89a with a 2-entry global palette.
fn build_tiny_gif() -> Vec<u8> {
    vec![
        b'G', b'I', b'F', b'8', b'9', b'a', // header
        2, 0, 2, 0, // 2x2 logical screen
        0x80, 0, 0, // GCT flag, size=2 entries
        0x30, 0x80, 0xc0, // color 0
        0x00, 0x00, 0x00, // color 1
        0x2c, // image descriptor
        0, 0, 0, 0, 2, 0, 2, 0, 0x00, // 2x2 @ (0,0), no LCT
        2,    // LZW min code size
        3,    // sub-block length
        0x04, 0x80, 0x02, // 3-bit LSB codes: clear(4), 0, 0, 0, 0, EOI(5)
        0x00, // block terminator
        0x3b, // trailer
    ]
}

fn temp_scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("nsc-v240-scratch-{}-{label}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

// ---------------------------------------------------------------------------
// 1. ABI Layout & Config Parsing
// ---------------------------------------------------------------------------

#[test]
#[cfg(target_pointer_width = "64")]
fn abi_v240_struct_layouts_match_header() {
    assert_eq!(size_of::<NscFrame>(), 120);
    assert_eq!(offset_of!(NscFrame, pixels), 32);
    assert_eq!(offset_of!(NscFrame, fourcc), 40);
    assert_eq!(offset_of!(NscFrame, color_matrix), 44);
    assert_eq!(offset_of!(NscFrame, color_range), 45);
    assert_eq!(offset_of!(NscFrame, modifier), 48);
    assert_eq!(offset_of!(NscFrame, planes), 60);
    assert_eq!(offset_of!(NscFrame, buffer_id), 112);

    assert_eq!(size_of::<NscSettings>(), 56);
    assert_eq!(offset_of!(NscSettings, cpu_nv12), 10);
    assert_eq!(offset_of!(NscSettings, optimize), 11);
    assert_eq!(offset_of!(NscSettings, max_fps), 12);
    assert_eq!(offset_of!(NscSettings, speed), 16);
    assert_eq!(offset_of!(NscSettings, render_dev), 40);
    assert_eq!(offset_of!(NscSettings, optimize_cache_dir), 48);

    let default_settings = Settings::default();
    assert!(default_settings.optimize);
    assert_eq!(default_settings.optimize_cache_dir, None);

    assert_eq!(size_of::<NscPlane>(), 12);
    assert_eq!(size_of::<NscPlayRequest>(), 40);
    assert_eq!(offset_of!(NscPlayRequest, width), 24);
    assert_eq!(offset_of!(NscPlayRequest, rule_fps), 32);
    assert_eq!(size_of::<NscExtraRect>(), 56);
    assert_eq!(offset_of!(NscExtraRect, fill), 48);
    assert_eq!(size_of::<NscWindowInfo>(), 32);
    assert_eq!(offset_of!(NscWindowInfo, hidden), 24);
    assert_eq!(size_of::<CRect>(), 56);
    assert_eq!(offset_of!(CRect, window), 40);

    assert_eq!(NSC_FRAME_OPAQUE_FD, 3);
    assert_eq!(MAX_FPS_LIMIT, 240);
    assert_eq!(sanitize_max_fps(-10), 0);
    assert_eq!(sanitize_max_fps(0), 0);
    assert_eq!(sanitize_max_fps(30), 30);
    assert_eq!(sanitize_max_fps(999), 240);
    assert_eq!(parse_max_fps("0"), Some(0));
    assert_eq!(parse_max_fps("off"), Some(0));
    assert_eq!(parse_max_fps("unlimited"), Some(0));
    assert_eq!(parse_max_fps("native"), Some(0));
    assert_eq!(parse_max_fps("30"), Some(30));
    assert_eq!(parse_max_fps("999"), Some(240));
    assert_eq!(parse_max_fps("bogus"), None);

    // Explicit v2.4.0 backend variants
    assert_eq!(Backend::parse("auto"), Some(Backend::Auto));
    assert_eq!(Backend::parse("gpu"), Some(Backend::Gpu));
    assert_eq!(Backend::parse("cpu"), Some(Backend::Cpu));
    assert_eq!(Backend::parse("vulkan"), Some(Backend::Vulkan));
    assert_eq!(Backend::parse("vk"), Some(Backend::Vulkan));
    assert_eq!(Backend::parse("vaapi"), Some(Backend::Vaapi));
    assert_eq!(Backend::parse("va"), Some(Backend::Vaapi));
    assert_eq!(Backend::parse("nvdec"), Some(Backend::Nvdec));
    assert_eq!(Backend::parse("cuda"), Some(Backend::Nvdec));
    assert_eq!(Backend::parse("invalid-backend"), None);
}

// ---------------------------------------------------------------------------
// 2. Synthetic Real-Codec CPU Matrix (Friend's Bug + All Codecs + NV12)
// ---------------------------------------------------------------------------

#[test]
fn cpu_h264_friend_failure_profiles_decode_cleanly() {
    let Some(fx) = fixtures() else { return };

    // (clip, expects_nv12_when_enabled, tolerance)
    let cases = [
        ("h264_high10.mp4", true, 6u8),
        ("h264_high422_8.mp4", true, 6),
        ("h264_high422_10.mp4", true, 6),
        ("h264_high444_8.mp4", true, 6),
        ("h264_high444_10.mp4", true, 6),
        ("h264_gbrp.mp4", false, 3), // Identity matrix -> always XRGB8888
        ("h264_interlaced.mp4", true, 8),
    ];

    for cpu_nv12 in [true, false] {
        let _sess = FfiSession::start(cpu_nv12);
        for (name, allows_nv12, tol) in cases {
            let Some(path) = require_clip(fx, name) else {
                continue;
            };
            let frame = resolve_cover(&path, (0, 0), None, Duration::from_secs(5))
                .unwrap_or_else(|e| panic!("{name} (cpu_nv12={cpu_nv12}) failed: {e}"));
            assert_eq!((frame.width, frame.height), (64, 36), "{name}");
            let want_fourcc = if cpu_nv12 && allows_nv12 {
                DRM_FORMAT_NV12
            } else {
                DRM_FORMAT_XRGB8888
            };
            assert_eq!(
                frame.fourcc, want_fourcc,
                "{name} (cpu_nv12={cpu_nv12}): unexpected fourcc"
            );
            let rgb = frame.sample_rgb(32, 18);
            assert_rgb_near(
                rgb,
                [TARGET_R, TARGET_G, TARGET_B],
                tol,
                &format!("{name} cpu_nv12={cpu_nv12}"),
            );
            assert!(
                drain_notification().is_none(),
                "{name}: unexpected notification"
            );
        }
    }
}

#[test]
fn cpu_color_matrices_and_ranges_match_solid_color() {
    let Some(fx) = fixtures() else { return };

    let cases = [
        ("h264_bt601_tv.mp4", COLOR_MATRIX_BT601, COLOR_RANGE_LIMITED),
        ("h264_bt709_tv.mp4", COLOR_MATRIX_BT709, COLOR_RANGE_LIMITED),
        ("h264_bt709_pc.mp4", COLOR_MATRIX_BT709, COLOR_RANGE_FULL),
        (
            "h264_bt2020_tv.mp4",
            COLOR_MATRIX_BT2020,
            COLOR_RANGE_LIMITED,
        ),
        ("h264_bt2020_pc.mp4", COLOR_MATRIX_BT2020, COLOR_RANGE_FULL),
    ];

    for cpu_nv12 in [true, false] {
        let _sess = FfiSession::start(cpu_nv12);
        for (name, want_matrix, want_range) in cases {
            let Some(path) = require_clip(fx, name) else {
                continue;
            };
            let frame = resolve_cover(&path, (0, 0), None, Duration::from_secs(5))
                .unwrap_or_else(|e| panic!("{name} (cpu_nv12={cpu_nv12}) failed: {e}"));
            assert_eq!((frame.width, frame.height), (64, 36), "{name}");
            if cpu_nv12 {
                assert_eq!(frame.fourcc, DRM_FORMAT_NV12, "{name}");
                assert_eq!(frame.color_matrix, want_matrix, "{name}: color_matrix");
                assert_eq!(frame.color_range, want_range, "{name}: color_range");
            } else {
                assert_eq!(frame.fourcc, DRM_FORMAT_XRGB8888, "{name}");
            }
            assert_rgb_near(
                frame.sample_rgb(32, 18),
                [TARGET_R, TARGET_G, TARGET_B],
                8,
                &format!("{name} cpu_nv12={cpu_nv12}"),
            );
        }
    }
}

#[test]
fn cpu_full_codec_matrix_h264_hevc_vp8_vp9_av1() {
    let Some(fx) = fixtures() else { return };

    let clips = [
        "h264_bt709_tv.mp4",
        "hevc_main8.mp4",
        "hevc_main10.mp4",
        "hevc_main10.mkv",
        "vp8.webm",
        "vp9_p0.webm",
        "vp9_p2_10.webm",
        "av1_main8.mp4",
        "av1_main10.mkv",
    ];

    for cpu_nv12 in [true, false] {
        let _sess = FfiSession::start(cpu_nv12);
        for name in clips {
            let Some(path) = require_clip(fx, name) else {
                continue;
            };
            let frame = resolve_cover(&path, (0, 0), None, Duration::from_secs(5))
                .unwrap_or_else(|e| panic!("{name} (cpu_nv12={cpu_nv12}) failed: {e}"));
            assert_eq!((frame.width, frame.height), (64, 36), "{name}");
            let want_fourcc = if cpu_nv12 {
                DRM_FORMAT_NV12
            } else {
                DRM_FORMAT_XRGB8888
            };
            assert_eq!(
                frame.fourcc, want_fourcc,
                "{name} (cpu_nv12={cpu_nv12}): fourcc"
            );
            assert_rgb_near(
                frame.sample_rgb(32, 18),
                [TARGET_R, TARGET_G, TARGET_B],
                8,
                &format!("{name} cpu_nv12={cpu_nv12}"),
            );
            assert!(
                drain_notification().is_none(),
                "{name}: unexpected notification"
            );
        }
    }
}

#[test]
fn cpu_nv12_runtime_refusal_falls_back_to_xrgb8888() {
    let Some(fx) = fixtures() else { return };
    let Some(path) = require_clip(fx, "h264_high10.mp4") else {
        return;
    };

    let _sess = FfiSession::start(true);
    let first = resolve_cover(&path, (0, 0), Some("1"), Duration::from_secs(5))
        .expect("initial NV12 frame");
    assert_eq!(first.fourcc, DRM_FORMAT_NV12);
    assert_eq!(first.plane_count, 2);
    assert_rgb_near(
        first.sample_rgb(32, 18),
        [TARGET_R, TARGET_G, TARGET_B],
        8,
        "before refuse_cpu_nv12",
    );

    nsc_refuse_cpu_nv12(first.cover_id);

    let c_path = CString::new(path.to_str().unwrap()).unwrap();
    let c_loop = CString::new("1").unwrap();
    let req = NscPlayRequest {
        rule_path: c_path.as_ptr(),
        rule_speed: null(),
        rule_loop: c_loop.as_ptr(),
        width: 0,
        height: 0,
        rule_fps: null(),
    };
    let mut out: NscFrame = unsafe { std::mem::zeroed() };
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut fallback: Option<CapturedFrame> = None;

    while Instant::now() < deadline {
        nsc_begin_frame();
        // SAFETY: req and out are valid for nsc_resolve.
        let ok = unsafe { nsc_resolve(&raw const req, &raw mut out) };
        if ok {
            let cap = copy_captured_frame(&out);
            nsc_end_frame();
            if cap.fourcc == DRM_FORMAT_XRGB8888 {
                fallback = Some(cap);
                break;
            }
            let _ = nsc_next_frame_us(cap.cover_id);
        } else {
            let cid = out.cover_id;
            nsc_end_frame();
            if cid != 0 {
                let _ = nsc_next_frame_us(cid);
            }
        }
        std::thread::sleep(Duration::from_millis(5));
    }

    let bgra = fallback.expect("expected XRGB8888 frame after nsc_refuse_cpu_nv12");
    assert!(
        bgra.generation > first.generation,
        "fallback BGRA frame must have newer generation"
    );
    assert_eq!((bgra.width, bgra.height), (64, 36));
    assert_rgb_near(
        bgra.sample_rgb(32, 18),
        [TARGET_R, TARGET_G, TARGET_B],
        8,
        "after refuse_cpu_nv12",
    );
    assert!(drain_notification().is_none());
}

#[test]
fn cpu_downscaling_high10_nv12_and_bgra() {
    let Some(fx) = fixtures() else { return };
    let Some(path) = require_clip(fx, "h264_high10_512x288.mp4") else {
        return;
    };

    for cpu_nv12 in [true, false] {
        let _sess = FfiSession::start(cpu_nv12);
        let frame = resolve_cover(&path, (200, 112), Some("1"), Duration::from_secs(5))
            .unwrap_or_else(|e| panic!("downscale cpu_nv12={cpu_nv12}: {e}"));
        assert!(
            frame.width >= 200 && frame.width < 512 && frame.height >= 112 && frame.height < 288,
            "expected downscaled frame covering 200x112 from 512x288, got {}x{}",
            frame.width,
            frame.height
        );
        let want_fourcc = if cpu_nv12 {
            DRM_FORMAT_NV12
        } else {
            DRM_FORMAT_XRGB8888
        };
        assert_eq!(frame.fourcc, want_fourcc);
        assert_rgb_near(
            frame.sample_rgb(frame.width / 2, frame.height / 2),
            [TARGET_R, TARGET_G, TARGET_B],
            8,
            &format!("downscaled cpu_nv12={cpu_nv12}"),
        );
    }
}

// ---------------------------------------------------------------------------
// 3. Odd Dimensions, 1-Frame Videos, Corrupt/Truncated Fuzzing, FIFO/OOM
// ---------------------------------------------------------------------------

#[test]
fn odd_dimensions_and_one_frame_videos_decode_cleanly() {
    let Some(fx) = fixtures() else { return };

    for cpu_nv12 in [true, false] {
        let _sess = FfiSession::start(cpu_nv12);
        for (name, want_w, want_h) in [
            ("odd_65x37_h264.mp4", 65u32, 37u32),
            ("odd_65x37_vp9.webm", 65, 37),
            ("odd_3x3_vp9.webm", 3, 3),
            ("odd_1x1_vp9.webm", 1, 1),
        ] {
            let Some(path) = require_clip(fx, name) else {
                continue;
            };
            let frame = resolve_cover(&path, (0, 0), Some("1"), Duration::from_secs(5))
                .unwrap_or_else(|e| panic!("{name} (cpu_nv12={cpu_nv12}): {e}"));
            assert_eq!((frame.width, frame.height), (want_w, want_h), "{name}");
            let want_fourcc = if cpu_nv12 {
                DRM_FORMAT_NV12
            } else {
                DRM_FORMAT_XRGB8888
            };
            assert_eq!(frame.fourcc, want_fourcc, "{name}");
            assert_rgb_near(
                frame.sample_rgb(want_w / 2, want_h / 2),
                [TARGET_R, TARGET_G, TARGET_B],
                10,
                &format!("{name} cpu_nv12={cpu_nv12}"),
            );
        }

        // 1-frame videos (looped and non-looped) must decode cleanly without erroring
        for name in ["oneframe.mp4", "oneframe.webm"] {
            let Some(path) = require_clip(fx, name) else {
                continue;
            };
            for loop_str in ["1", "0"] {
                let frame = resolve_cover(&path, (0, 0), Some(loop_str), Duration::from_secs(5))
                    .unwrap_or_else(|e| panic!("{name} loop={loop_str}: {e}"));
                assert_eq!((frame.width, frame.height), (64, 36));
                let _ = nsc_next_frame_us(frame.cover_id);
                std::thread::sleep(Duration::from_millis(30));
                assert!(
                    drain_notification().is_none(),
                    "{name} loop={loop_str}: unexpected error after 1st frame"
                );
            }
        }
    }
}

#[test]
fn truncated_corrupt_and_garbage_media_never_panic() {
    let dir = temp_scratch("corrupt");
    let settings = Settings {
        backend: Backend::Cpu,
        ..Settings::default()
    };

    // Build baseline valid blobs (PNG, GIF, JPEG from repo data, plus ffmpeg videos if available)
    let mut samples: Vec<(&str, Vec<u8>)> = vec![
        (
            "png",
            build_png(
                4,
                4,
                6,
                &[
                    0, 48, 128, 192, 255, 48, 128, 192, 255, 48, 128, 192, 255, 48, 128, 192, 255,
                ]
                .repeat(4),
            ),
        ),
        ("gif", build_tiny_gif()),
    ];
    let jpg_fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/orange.jpg");
    if let Ok(bytes) = std::fs::read(&jpg_fixture) {
        samples.push(("jpg", bytes));
    }
    if let Some(fx) = fixtures() {
        for (ext, name) in [
            ("mp4", "h264_bt709_tv.mp4"),
            ("mkv", "hevc_main10.mkv"),
            ("webm", "vp9_p0.webm"),
        ] {
            if let Ok(bytes) = std::fs::read(fx.path(name)) {
                samples.push((ext, bytes));
            }
        }
    }

    let exercise = |path: &Path| {
        let play = PlayParams {
            path: path.to_path_buf(),
            speed: 1.0,
            looped: false,
            max_fps: 0,
        };
        if let Ok(mut src) = noshare_cover::media::open(&play, &settings) {
            src.shown();
            let t0 = Instant::now();
            for i in 0..4 {
                let _ = src.poll(t0 + Duration::from_millis(i * 10));
            }
        }
    };

    for (ext, valid) in &samples {
        let n = valid.len();
        let cuts = [0, 1, 4, 8, 16, 32, n / 4, n / 2, n.saturating_sub(1)];
        for (i, &cut) in cuts.iter().enumerate() {
            let p = dir.join(format!("trunc-{i}.{ext}"));
            std::fs::write(&p, &valid[..cut.min(n)]).unwrap();
            exercise(&p);
        }

        // Corrupted mid-stream bytes
        let mut flipped = valid.clone();
        if flipped.len() > 24 {
            for b in &mut flipped[16..24] {
                *b ^= 0xFF;
            }
        }
        let p_flip = dir.join(format!("corrupt.{ext}"));
        std::fs::write(&p_flip, &flipped).unwrap();
        exercise(&p_flip);

        // Pure garbage
        let p_garbage = dir.join(format!("garbage.{ext}"));
        std::fs::write(&p_garbage, [0xDE, 0xAD, 0xBE, 0xEF].repeat(64)).unwrap();
        exercise(&p_garbage);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn directory_fifo_and_zero_byte_files_rejected_without_hang() {
    let dir = temp_scratch("nonregular");
    let settings = Settings {
        backend: Backend::Cpu,
        ..Settings::default()
    };

    // 1. 0-byte files across all supported extensions
    for ext in ["png", "jpg", "gif", "mp4", "mkv", "webm"] {
        let p = dir.join(format!("empty.{ext}"));
        std::fs::write(&p, b"").unwrap();
        let play = PlayParams {
            path: p,
            speed: 1.0,
            looped: false,
            max_fps: 0,
        };
        assert!(
            noshare_cover::media::open(&play, &settings).is_err(),
            "0-byte .{ext} must fail cleanly"
        );
    }

    // 2. Directory masquerading as a media file
    for name in ["fake.png", "fake.mp4"] {
        let sub = dir.join(name);
        std::fs::create_dir_all(&sub).unwrap();
        let play = PlayParams {
            path: sub,
            speed: 1.0,
            looped: false,
            max_fps: 0,
        };
        assert!(
            noshare_cover::media::open(&play, &settings).is_err(),
            "directory {name} must fail cleanly"
        );
    }

    // 3. Named pipe (FIFO) with NO writer: must reject immediately without blocking!
    for name in ["hang.png", "hang.mp4"] {
        let fifo = dir.join(name);
        let c_fifo = CString::new(fifo.to_str().unwrap()).unwrap();
        // SAFETY: valid NUL-terminated path for mkfifo.
        let rc = unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o600) };
        assert_eq!(rc, 0, "mkfifo failed for {name}");

        let play = PlayParams {
            path: fifo,
            speed: 1.0,
            looped: false,
            max_fps: 0,
        };
        let t0 = Instant::now();
        let res = noshare_cover::media::open(&play, &settings);
        let elapsed = t0.elapsed();
        assert!(res.is_err(), "FIFO {name} must be rejected");
        assert!(
            elapsed < Duration::from_millis(250),
            "FIFO {name} must reject immediately, took {elapsed:?}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn oversized_image_headers_rejected_without_oom_and_opaque_png_uses_xrgb() {
    let dir = temp_scratch("oom-headers");

    // 1. 65536x65536 RGBA PNG (16 GiB)
    let huge_rgba_png = dir.join("huge-rgba.png");
    std::fs::write(&huge_rgba_png, build_png(65536, 65536, 6, &[0])).unwrap();
    let t0 = Instant::now();
    assert!(StillSource::open(&huge_rgba_png).is_err());
    assert!(t0.elapsed() < Duration::from_millis(250));

    // 2. 20000x20000 8-bit grayscale PNG (400 MiB gray -> 1.6 GiB BGRA > 512 MiB cap)
    let huge_gray_png = dir.join("huge-gray.png");
    std::fs::write(&huge_gray_png, build_png(20000, 20000, 0, &[0])).unwrap();
    let t0 = Instant::now();
    assert!(StillSource::open(&huge_gray_png).is_err());
    assert!(t0.elapsed() < Duration::from_millis(250));

    // 3. 16384x16384 RGB JPEG header (1 GiB BGRA > 512 MiB cap)
    let huge_jpg = dir.join("huge.jpg");
    let jpeg_sof0_16k: &[u8] = &[
        0xFF, 0xD8, // SOI
        0xFF, 0xC0, 0x00, 0x11, 0x08, // SOF0, len=17, 8-bit
        0x40, 0x00, // height = 16384
        0x40, 0x00, // width = 16384
        0x03, // 3 components
        0x01, 0x11, 0x00, 0x02, 0x11, 0x00, 0x03, 0x11, 0x00, // Y, Cb, Cr
        0xFF, 0xD9, // EOI
    ];
    std::fs::write(&huge_jpg, jpeg_sof0_16k).unwrap();
    let t0 = Instant::now();
    assert!(StillSource::open(&huge_jpg).is_err());
    assert!(t0.elapsed() < Duration::from_millis(250));

    // 4. 65535x65535 GIF logical screen (17 GiB)
    let huge_gif = dir.join("huge.gif");
    let gif_65k: &[u8] = &[
        b'G', b'I', b'F', b'8', b'9', b'a', // header
        0xFF, 0xFF, 0xFF, 0xFF, // 65535x65535
        0x00, 0x00, 0x00, // flags
        0x3B, // trailer
    ];
    std::fs::write(&huge_gif, gif_65k).unwrap();
    let t0 = Instant::now();
    assert!(GifSource::open(&huge_gif, 1.0, true, 0).is_err());
    assert!(t0.elapsed() < Duration::from_millis(250));

    // 5. Opaque RGB PNG -> DRM_FORMAT_XRGB8888; translucent RGBA PNG -> DRM_FORMAT_ARGB8888
    let opaque_png = dir.join("opaque.png");
    let mut rgb_row = vec![0u8];
    rgb_row.extend([TARGET_R, TARGET_G, TARGET_B].repeat(4));
    let rgb_rows = rgb_row.repeat(4);
    std::fs::write(&opaque_png, build_png(4, 4, 2, &rgb_rows)).unwrap();

    let alpha_png = dir.join("alpha.png");
    let mut rgba_row = vec![0u8];
    rgba_row.extend([TARGET_R, TARGET_G, TARGET_B, 128].repeat(4));
    let rgba_rows = rgba_row.repeat(4);
    std::fs::write(&alpha_png, build_png(4, 4, 6, &rgba_rows)).unwrap();

    let _sess = FfiSession::start(true);
    let f_opaque =
        resolve_cover(&opaque_png, (0, 0), None, Duration::from_secs(3)).expect("opaque PNG");
    assert_eq!(f_opaque.fourcc, DRM_FORMAT_XRGB8888);
    assert_eq!(f_opaque.sample_rgb(1, 1), [TARGET_R, TARGET_G, TARGET_B]);
    assert_eq!(f_opaque.sample_alpha(1, 1), 255);

    let f_alpha =
        resolve_cover(&alpha_png, (0, 0), None, Duration::from_secs(3)).expect("alpha PNG");
    assert_eq!(f_alpha.fourcc, DRM_FORMAT_ARGB8888);
    assert_eq!(f_alpha.sample_alpha(1, 1), 128);

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// 4. FFI Boundary Matrix, Extra-Rect Clamping, and Notification Dedup
// ---------------------------------------------------------------------------

#[test]
fn ffi_boundary_matrix_nulls_extremes_and_lifecycle() {
    let _lock = FFI_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    nsc_shutdown();

    // A. Pre-init calls must return safe defaults and never panic
    assert_eq!(nsc_epoch(), 0);
    nsc_begin_frame();
    nsc_set_wait_first(true);
    unsafe { nsc_set_settings(null()) };
    unsafe { nsc_prewarm(null()) };
    let mut frame: NscFrame = unsafe { std::mem::zeroed() };
    assert!(!unsafe { nsc_resolve(null(), null_mut()) });
    assert!(!unsafe { nsc_resolve(null(), &raw mut frame) });
    assert_eq!(nsc_next_frame_us(0), -1);
    assert_eq!(nsc_next_frame_us(u64::MAX), -1);
    nsc_refuse_video_memory(0);
    nsc_refuse_cpu_nv12(0);
    unsafe { nsc_set_nv12_modifiers(null(), 0) };
    unsafe { nsc_set_nv12_modifiers(null(), 16) };
    unsafe { nsc_set_gl_uuids(null(), null(), 0) };
    unsafe { nsc_set_gl_uuids(null(), null(), usize::MAX) };
    assert_eq!(nsc_defer_dmabuf_release(0), 0);
    assert_eq!(nsc_defer_dmabuf_release(u64::MAX), 0);
    nsc_release_deferred(0, 0);
    nsc_release_deferred(999, 999);
    let mut evicted = [0u64; 8];
    assert_eq!(unsafe { nsc_take_evicted_buffers(null_mut(), 0) }, 0);
    assert_eq!(unsafe { nsc_take_evicted_buffers(null_mut(), 8) }, 0);
    assert_eq!(
        unsafe { nsc_take_evicted_buffers(evicted.as_mut_ptr(), evicted.len()) },
        0
    );
    assert!(!nsc_cover_alive(0));
    assert!(!nsc_gc(true));
    assert_eq!(unsafe { nsc_take_notification(null_mut(), 0) }, 0);
    let mut nbuf = [0 as c_char; 16];
    assert_eq!(unsafe { nsc_take_notification(nbuf.as_mut_ptr(), 0) }, 0);
    assert!(!nsc_has_extra_rects());
    assert_eq!(unsafe { nsc_extra_rects(0, null_mut(), 0) }, 0);
    assert_eq!(
        unsafe { nsc_annotate_clients(null(), 0, false, null(), 0, null_mut(), 0) },
        0
    );
    nsc_end_frame();
    nsc_shutdown();

    // B. Post-init calls with NULLs, non-UTF-8 strings, extreme floats, and huge counts
    assert!(nsc_init());
    let invalid_utf8: &[u8] = b"/tmp/\xff\xfe/bad.png\0";
    let invalid_ptr = invalid_utf8.as_ptr().cast::<c_char>();
    for (idx, bad_speed) in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -5.0, 1e300]
        .into_iter()
        .enumerate()
    {
        let mut s: NscSettings = unsafe { std::mem::zeroed() };
        s.path_cover = invalid_ptr;
        s.no_file = true;
        s.cpu_nv12 = true;
        s.optimize = [0u8, 1, 255, 0, 1][idx];
        s.max_fps = u16::MAX;
        s.speed = bad_speed;
        s.backend = invalid_ptr;
        s.gpu_device = invalid_ptr;
        s.render_dev = 0;
        s.optimize_cache_dir = invalid_ptr;
        unsafe { nsc_set_settings(&raw const s) };
    }

    let req_nulls = NscPlayRequest {
        rule_path: invalid_ptr,
        rule_speed: invalid_ptr,
        rule_loop: invalid_ptr,
        width: 0,
        height: 0,
        rule_fps: invalid_ptr,
    };
    unsafe { nsc_prewarm(&raw const req_nulls) };
    nsc_begin_frame();
    assert!(!unsafe { nsc_resolve(&raw const req_nulls, null_mut()) });
    assert!(!unsafe { nsc_resolve(&raw const req_nulls, &raw mut frame) });
    assert_eq!(frame.kind, NSC_FRAME_NONE);
    nsc_end_frame();

    // NV12 modifiers, GL UUIDs, deferred tokens & evicted buffer drain boundary checks
    let mods = [0u64, 0x0300_0000_0060_6010];
    unsafe { nsc_set_nv12_modifiers(mods.as_ptr(), mods.len()) };
    unsafe { nsc_set_nv12_modifiers(null(), usize::MAX) };
    let drv_uuid = [0xABu8; 16];
    let dev_uuids = [0xCDu8; 32 * 16];
    unsafe { nsc_set_gl_uuids(drv_uuid.as_ptr(), null(), usize::MAX) };
    unsafe { nsc_set_gl_uuids(drv_uuid.as_ptr(), dev_uuids.as_ptr(), 1) };
    unsafe { nsc_set_gl_uuids(drv_uuid.as_ptr(), dev_uuids.as_ptr(), 64) };
    assert_eq!(nsc_defer_dmabuf_release(999_999), 0);
    nsc_release_deferred(999_999, 1);
    nsc_release_deferred(0, 0);
    assert_eq!(
        unsafe { nsc_take_evicted_buffers(null_mut(), usize::MAX) },
        0
    );
    assert_eq!(
        unsafe { nsc_take_evicted_buffers(evicted.as_mut_ptr(), evicted.len()) },
        0
    );
    nsc_refuse_cpu_nv12(999_999);
    nsc_refuse_video_memory(999_999);

    // Annotate clients edge cases
    let sample_txt = b"Window 1234 -> test:\n\tclass: foo\n";
    let mut out_txt = [0 as c_char; 64];
    assert_eq!(
        unsafe {
            nsc_annotate_clients(
                sample_txt.as_ptr().cast(),
                sample_txt.len(),
                false,
                null(),
                5,
                out_txt.as_mut_ptr(),
                out_txt.len(),
            )
        },
        0
    );

    // Extra rects C API: count = usize::MAX must clamp cleanly without panic or OOB!
    assert!(nsc_api_api_version() >= 2);
    let client = unsafe { nsc_api_register_client(null()) };
    assert_ne!(client, 0);
    // NULL rects + count == 0 clears cleanly; NULL rects + usize::MAX is rejected safely
    assert!(unsafe { nsc_api_set_rects(client, 0, null(), 0) });
    assert!(!unsafe { nsc_api_set_rects(client, 0, null(), usize::MAX) });
    assert!(!nsc_has_extra_rects());
    // Valid buffer + usize::MAX must be rejected cleanly before from_raw_parts (byte overflow)
    let many = vec![
        CRect {
            x: 10.0,
            y: 20.0,
            w: 100.0,
            h: 50.0,
            rounding: 4.0,
            window: 0,
            fill: 0,
        };
        5000
    ];
    assert!(!unsafe { nsc_api_set_rects(client, 1, many.as_ptr(), usize::MAX) });
    // Excess valid count (> MAX_RECTS_PER_CLIENT) is accepted and clamped to 4096
    assert!(unsafe { nsc_api_set_rects(client, 1, many.as_ptr(), many.len()) });
    assert!(nsc_has_extra_rects());
    let total = unsafe { nsc_extra_rects(1, null_mut(), 0) };
    assert_eq!(total, 4096, "expected count clamped to 4096, got {total}");
    let mut small_out: [NscExtraRect; 2] = unsafe { std::mem::zeroed() };
    assert_eq!(
        unsafe { nsc_extra_rects(1, small_out.as_mut_ptr(), small_out.len()) },
        total
    );

    unsafe extern "C" fn gone_noop(_user: *mut c_void) {}
    assert!(unsafe { nsc_api_set_gone_callback(client, Some(gone_noop), null_mut()) });
    nsc_api_notify_gone();
    assert!(nsc_api_clear_client_rects(client));
    nsc_api_unregister_client(client);
    nsc_api_add_extra_rect(0, f64::NAN, 0.0, 10.0, 10.0, 0.0);
    nsc_api_clear_extra_rects();

    // Ensure DMABUF / OPAQUE_FD constants are referenced and distinct
    assert_ne!(NSC_FRAME_CPU, NSC_FRAME_DMABUF);
    assert_ne!(NSC_FRAME_DMABUF, NSC_FRAME_OPAQUE_FD);

    // C. Post-shutdown calls return safe defaults
    nsc_shutdown();
    assert_eq!(nsc_epoch(), 0);
    assert!(!unsafe { nsc_resolve(&raw const req_nulls, &raw mut frame) });
    assert!(!nsc_has_extra_rects());
}

#[test]
fn alternating_broken_covers_do_not_spam_notifications() {
    // 1. Unit-level Notifier dedup check (A, B, A, B -> only A, B once)
    let mut n = Notifier::default();
    n.push("broken A");
    n.push("broken B");
    n.push("broken A");
    n.push("broken B");
    assert_eq!(n.pop().as_deref(), Some("broken A"));
    assert_eq!(n.pop().as_deref(), Some("broken B"));
    assert_eq!(n.pop(), None, "alternating A, B, A, B must not repeat");
    n.reset();
    n.push("broken A");
    assert_eq!(n.pop().as_deref(), Some("broken A"));

    // 2. End-to-end FFI check across two alternating missing covers + idle GC
    let _sess = FfiSession::start(false);
    let a = Path::new("/definitely/missing-v240-a.gif");
    let b = Path::new("/definitely/missing-v240-b.gif");

    let err_a = resolve_cover(a, (0, 0), None, Duration::from_secs(3)).unwrap_err();
    assert!(err_a.contains("missing-v240-a.gif"), "{err_a}");
    let err_b = resolve_cover(b, (0, 0), None, Duration::from_secs(3)).unwrap_err();
    assert!(err_b.contains("missing-v240-b.gif"), "{err_b}");

    // Force GC eviction (simulating idle GC between capture cycles) and resolve A, B again
    let _ = nsc_gc(true);
    let c_a = CString::new(a.to_str().unwrap()).unwrap();
    let c_b = CString::new(b.to_str().unwrap()).unwrap();
    let mut out: NscFrame = unsafe { std::mem::zeroed() };
    for _ in 0..3 {
        for ptr in [c_a.as_ptr(), c_b.as_ptr()] {
            let req = NscPlayRequest {
                rule_path: ptr,
                rule_speed: null(),
                rule_loop: null(),
                width: 0,
                height: 0,
                rule_fps: null(),
            };
            nsc_begin_frame();
            assert!(!unsafe { nsc_resolve(&raw const req, &raw mut out) });
            nsc_end_frame();
            std::thread::sleep(Duration::from_millis(15));
        }
    }
    assert_eq!(
        drain_notification(),
        None,
        "alternating missing covers after GC must not re-spam notifications"
    );
}

// ---------------------------------------------------------------------------
// 5. Wave 3: Real-Time `fps` Cap, Microsecond `nsc_next_frame_us`, GIF Delta
// ---------------------------------------------------------------------------

#[test]
fn cpu_fps_cap_global_rule_override_and_microsecond_cadence() {
    let Some(fx) = fixtures() else { return };
    let Some(clip) = require_clip(fx, "h264_60fps.mp4") else {
        return;
    };

    let dir = temp_scratch("fps-cap");
    let broken_mp4 = dir.join("broken.mp4");
    std::fs::write(&broken_mp4, [0xDE, 0xAD, 0xBE, 0xEF].repeat(64)).unwrap();

    let sess = FfiSession::start(true);

    // 1. Permanently failed cover must return -1 from nsc_next_frame_us (no render-loop spin).
    let err = resolve_cover(&broken_mp4, (0, 0), None, Duration::from_secs(3))
        .expect_err("garbage mp4 must fail");
    assert!(!err.is_empty());
    let c_broken = CString::new(broken_mp4.to_str().unwrap()).unwrap();
    let broken_req = NscPlayRequest {
        rule_path: c_broken.as_ptr(),
        rule_speed: null(),
        rule_loop: null(),
        width: 0,
        height: 0,
        rule_fps: null(),
    };
    let mut out: NscFrame = unsafe { std::mem::zeroed() };
    nsc_begin_frame();
    assert!(!unsafe { nsc_resolve(&raw const broken_req, &raw mut out) });
    let failed_cid = out.cover_id;
    nsc_end_frame();
    assert_ne!(failed_cid, 0);
    assert_eq!(
        nsc_next_frame_us(failed_cid),
        -1,
        "permanently failed cover must return -1 from nsc_next_frame_us"
    );

    // 2. Global `max_fps = 15` caps a 60fps clip without slowing playback or exceeding 15fps.
    sess.apply_cpu_settings_with_fps(true, true, 1.0, 15);
    let capped_first = resolve_cover(&clip, (0, 0), Some("1"), Duration::from_secs(5))
        .expect("15fps capped 60fps clip");
    assert_eq!((capped_first.width, capped_first.height), (64, 36));
    assert_eq!(capped_first.fourcc, DRM_FORMAT_NV12);

    let c_clip = CString::new(clip.to_str().unwrap()).unwrap();
    let c_loop = CString::new("1").unwrap();
    let req_global = NscPlayRequest {
        rule_path: c_clip.as_ptr(),
        rule_speed: null(),
        rule_loop: c_loop.as_ptr(),
        width: 0,
        height: 0,
        rule_fps: null(),
    };
    let mut last_gen = capped_first.generation;
    let mut distinct_gens = 1usize;
    let start = Instant::now();
    let sample_window = Duration::from_millis(320);
    while start.elapsed() < sample_window {
        nsc_begin_frame();
        if unsafe { nsc_resolve(&raw const req_global, &raw mut out) } && out.generation != last_gen
        {
            last_gen = out.generation;
            distinct_gens += 1;
        }
        nsc_end_frame();
        let next_us = nsc_next_frame_us(capped_first.cover_id);
        assert!(
            next_us >= 0,
            "live looped cover returned negative nsc_next_frame_us: {next_us}"
        );
        std::thread::sleep(Duration::from_millis(8));
    }
    let elapsed = start.elapsed();
    let max_expected = (elapsed.as_secs_f64() * 15.0).ceil() as usize + 3;
    assert!(
        distinct_gens >= 2 && distinct_gens <= max_expected,
        "15fps cap emitted {distinct_gens} frames in {elapsed:?} (expected 2..={max_expected})"
    );

    // 3. Per-rule `rule_fps` overrides create distinct cache entries ("0" = unlimited, "999" = 240).
    let uncapped =
        resolve_cover_with_fps(&clip, (0, 0), Some("1"), Some("0"), Duration::from_secs(5))
            .expect("rule_fps=0 override");
    assert_ne!(
        uncapped.cover_id, capped_first.cover_id,
        "rule_fps=0 must not collide with global max_fps=15 cover"
    );
    let clamped = resolve_cover_with_fps(
        &clip,
        (0, 0),
        Some("1"),
        Some("999"),
        Duration::from_secs(5),
    )
    .expect("rule_fps=999 clamped to 240");
    assert_ne!(clamped.cover_id, capped_first.cover_id);
    assert_ne!(clamped.cover_id, uncapped.cover_id);
    assert!(
        drain_notification().is_none(),
        "valid rule_fps values must not emit notifications"
    );

    // 4. Invalid `rule_fps` warns once (deduped) and falls back to global `max_fps` cache entry.
    let c_bogus = CString::new("bogus").unwrap();
    let req_bogus = NscPlayRequest {
        rule_path: c_clip.as_ptr(),
        rule_speed: null(),
        rule_loop: c_loop.as_ptr(),
        width: 0,
        height: 0,
        rule_fps: c_bogus.as_ptr(),
    };
    unsafe { nsc_prewarm(&raw const req_bogus) };
    let warn = drain_notification().expect("invalid rule_fps must emit warning once");
    assert!(
        warn.contains("invalid rule fps") && warn.contains("bogus"),
        "unexpected rule_fps warning: {warn}"
    );
    let fallback = resolve_cover_with_fps(
        &clip,
        (0, 0),
        Some("1"),
        Some("bogus"),
        Duration::from_secs(5),
    )
    .expect("invalid rule_fps must fall back cleanly to global max_fps");
    assert_eq!(
        fallback.cover_id, capped_first.cover_id,
        "invalid rule_fps must fall back to global max_fps=15 cache entry"
    );
    assert_eq!(
        drain_notification(),
        None,
        "invalid rule_fps warning must not repeat on subsequent resolves"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn gif_fps_cap_preserves_delta_canvas_and_skips_renders() {
    let dir = temp_scratch("gif-fps");
    let path = dir.join("delta.gif");

    // 4x4 3-frame animated GIF with DisposalMethod::Keep:
    //   palette: 0 = #102030 (bg), 1 = #e02020 (frame 1 top-left), 2 = #20e040 (frame 2 bottom-right)
    //   Frame 0: [0ms, 20ms)    full 4x4 bg
    //   Frame 1: [20ms, 120ms)  2x2 sub-rect at (0,0) = color 1 (SKIPPED by 10fps gate!)
    //   Frame 2: [120ms, 220ms) 2x2 sub-rect at (2,2) = color 2 (KEPT by 10fps gate!)
    let palette = [
        0x10, 0x20, 0x30, 0xe0, 0x20, 0x20, 0x20, 0xe0, 0x40, 0, 0, 0,
    ];
    {
        let mut f = std::fs::File::create(&path).unwrap();
        let mut enc = GifEncoder::new(&mut f, 4, 4, &palette).unwrap();
        enc.set_repeat(Repeat::Infinite).unwrap();

        let f0 = GifEncFrame {
            width: 4,
            height: 4,
            delay: 2, // 20 ms
            dispose: DisposalMethod::Keep,
            buffer: std::borrow::Cow::Borrowed(&[0u8; 16]),
            ..GifEncFrame::default()
        };
        enc.write_frame(&f0).unwrap();

        let f1 = GifEncFrame {
            left: 0,
            top: 0,
            width: 2,
            height: 2,
            delay: 10, // 100 ms
            dispose: DisposalMethod::Keep,
            buffer: std::borrow::Cow::Borrowed(&[1u8; 4]),
            ..GifEncFrame::default()
        };
        enc.write_frame(&f1).unwrap();

        let f2 = GifEncFrame {
            left: 2,
            top: 2,
            width: 2,
            height: 2,
            delay: 10, // 100 ms
            dispose: DisposalMethod::Keep,
            buffer: std::borrow::Cow::Borrowed(&[2u8; 4]),
            ..GifEncFrame::default()
        };
        enc.write_frame(&f2).unwrap();
    }

    let mut src = GifSource::open(&path, 1.0, true, 10).expect("open delta gif with 10fps cap");
    src.shown();
    let t0 = Instant::now();

    // Frame 0 at t0: always emitted (generation = 1)
    let first = src
        .poll(t0)
        .expect("poll frame 0")
        .expect("frame 0 must render");
    assert_eq!(first.generation, 1);

    // Frame 1 at t0 + 25ms: skipped by 10fps (100ms min gap), yet delta MUST composite onto canvas
    assert!(
        src.poll(t0 + Duration::from_millis(25))
            .expect("poll frame 1")
            .is_none(),
        "frame 1 at 25ms must be skipped under 10fps cap"
    );
    let wait_us = src
        .next_frame_in(t0 + Duration::from_millis(25))
        .expect("next_frame_in while gated");
    assert!(
        wait_us >= Duration::from_millis(70) && wait_us <= Duration::from_millis(80),
        "expected next_frame_in clamped to ~75ms FpsGate tick, got {wait_us:?}"
    );

    // Frame 2 at t0 + 130ms: accepted (generation = 2); must show BOTH frame 1 & frame 2 deltas!
    let third = src
        .poll(t0 + Duration::from_millis(130))
        .expect("poll frame 2")
        .expect("frame 2 at 130ms must render");
    assert_eq!(third.generation, 2);
    let FrameData::Cpu(cpu) = third.data else {
        panic!("expected CPU frame from GifSource");
    };
    let px = |x: usize, y: usize| -> [u8; 3] {
        let i = y * cpu.stride as usize + x * 4;
        [cpu.pixels[i + 2], cpu.pixels[i + 1], cpu.pixels[i]]
    };
    assert_eq!(
        px(0, 0),
        [0xe0, 0x20, 0x20],
        "skipped frame 1 delta at (0,0) must be preserved on canvas"
    );
    assert_eq!(
        px(2, 2),
        [0x20, 0xe0, 0x40],
        "frame 2 delta at (2,2) must be rendered"
    );
    assert_eq!(
        px(3, 0),
        [0x10, 0x20, 0x30],
        "untouched frame 0 background at (3,0) must remain intact"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// 6. Wave 4: Auto Video Optimizer (`memfd` Hot-Swap, Disk Cache, `fps` Bake)
// ---------------------------------------------------------------------------

fn list_dir_names(dir: &Path) -> Vec<String> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut names: Vec<String> = rd
        .filter_map(Result::ok)
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    names.sort();
    names
}

fn ffprobe_stream_kv(path: &Path, entries: &str) -> std::collections::HashMap<String, String> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            entries,
            "-of",
            "default=nw=1",
        ])
        .arg(path)
        .output()
        .expect("run ffprobe on optimized mp4");
    assert!(
        out.status.success(),
        "ffprobe failed on {}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    let mut map = std::collections::HashMap::new();
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        if let Some((k, v)) = line.split_once('=') {
            map.insert(k.trim().to_owned(), v.trim().to_owned());
        }
    }
    map
}

fn parse_rate_ratio(raw: &str) -> f64 {
    if let Some((num, den)) = raw.split_once('/') {
        let n: f64 = num.parse().expect("rate num");
        let d: f64 = den.parse().expect("rate den");
        if d > 0.0 {
            return n / d;
        }
    }
    raw.parse().expect("rate float")
}

#[test]
fn optimize_ram_memfd_hot_swap_and_disk_cache_reuse() {
    let Some(fx) = fixtures() else { return };
    let Some(high10_small) = require_clip(fx, "h264_high10.mp4") else {
        return;
    };
    let Some(high10_big) = require_clip(fx, "h264_high10_512x288.mp4") else {
        return;
    };
    let Some(clip_60fps) = require_clip(fx, "h264_60fps.mp4") else {
        return;
    };

    let dir = temp_scratch("optimize");
    let disk_dir = dir.join("disk-cache");
    let fps_dir = dir.join("fps-cache");
    std::fs::create_dir_all(&disk_dir).unwrap();
    std::fs::create_dir_all(&fps_dir).unwrap();

    let sess = FfiSession::start(true);

    // 1. `optimize = false`: never creates cache files even when `optimize_cache_dir` is set.
    sess.apply_cpu_settings_full(true, true, 1.0, 0, false, disk_dir.to_str().unwrap());
    let raw = resolve_cover(&high10_small, (0, 0), Some("1"), Duration::from_secs(5))
        .expect("decode high10 with optimize=false");
    assert_eq!((raw.width, raw.height), (64, 36));
    assert_rgb_near(
        raw.sample_rgb(32, 18),
        [TARGET_R, TARGET_G, TARGET_B],
        8,
        "optimize=false",
    );
    std::thread::sleep(Duration::from_millis(120));
    assert!(
        list_dir_names(&disk_dir).is_empty(),
        "optimize=false must not write any cache files: {:?}",
        list_dir_names(&disk_dir)
    );

    // 2. RAM-only `memfd` mode (`optimize = true`, `optimize_cache_dir = ""`):
    //    seamless hot-swap bumps cover_id with ZERO black frames and ZERO disk writes.
    sess.apply_cpu_settings_full(true, true, 1.0, 0, true, "");
    let initial = resolve_cover(&high10_big, (0, 0), Some("1"), Duration::from_secs(5))
        .expect("initial high10_512x288 before hot-swap");
    assert_eq!((initial.width, initial.height), (512, 288));
    assert_eq!(initial.fourcc, DRM_FORMAT_NV12);
    assert_rgb_near(
        initial.sample_rgb(256, 144),
        [TARGET_R, TARGET_G, TARGET_B],
        8,
        "ram memfd pre-swap",
    );

    let c_big = CString::new(high10_big.to_str().unwrap()).unwrap();
    let c_loop = CString::new("1").unwrap();
    let req_big = NscPlayRequest {
        rule_path: c_big.as_ptr(),
        rule_speed: null(),
        rule_loop: c_loop.as_ptr(),
        width: 0,
        height: 0,
        rule_fps: null(),
    };
    let mut out: NscFrame = unsafe { std::mem::zeroed() };
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut swapped: Option<CapturedFrame> = None;
    while Instant::now() < deadline {
        nsc_begin_frame();
        let ok = unsafe { nsc_resolve(&raw const req_big, &raw mut out) };
        assert!(
            ok,
            "seamless RAM memfd hot-swap must never flash a black frame"
        );
        let cap = copy_captured_frame(&out);
        nsc_end_frame();
        if cap.cover_id != initial.cover_id {
            swapped = Some(cap);
            break;
        }
        let _ = nsc_next_frame_us(cap.cover_id);
        std::thread::sleep(Duration::from_millis(10));
    }
    let swapped = swapped.expect("expected RAM memfd hot-swap to bump cover_id");
    assert_eq!((swapped.width, swapped.height), (512, 288));
    assert_eq!(swapped.fourcc, DRM_FORMAT_NV12);
    assert_rgb_near(
        swapped.sample_rgb(256, 144),
        [TARGET_R, TARGET_G, TARGET_B],
        8,
        "ram memfd post-swap",
    );
    assert!(
        drain_notification().is_none(),
        "RAM memfd hot-swap must not emit error notifications"
    );
    assert!(
        list_dir_names(&disk_dir).is_empty(),
        "RAM-only mode must never write to disk"
    );

    // 3. Optional disk cache (`optimize = true`, `optimize_cache_dir = <disk_dir>`):
    //    writes atomic `nsc-*-v1.mp4` (H.264 8-bit yuv420p refs=1 bf=0) and reuses it after GC.
    sess.apply_cpu_settings_full(true, true, 1.0, 0, true, disk_dir.to_str().unwrap());
    let disk_first = resolve_cover(&high10_small, (0, 0), Some("1"), Duration::from_secs(5))
        .expect("high10 with disk cache");
    assert_eq!((disk_first.width, disk_first.height), (64, 36));
    assert_rgb_near(
        disk_first.sample_rgb(32, 18),
        [TARGET_R, TARGET_G, TARGET_B],
        8,
        "disk cache initial",
    );

    let c_small = CString::new(high10_small.to_str().unwrap()).unwrap();
    let req_small = NscPlayRequest {
        rule_path: c_small.as_ptr(),
        rule_speed: null(),
        rule_loop: c_loop.as_ptr(),
        width: 0,
        height: 0,
        rule_fps: null(),
    };
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut cached_name: Option<String> = None;
    while Instant::now() < deadline {
        nsc_begin_frame();
        let ok = unsafe { nsc_resolve(&raw const req_small, &raw mut out) };
        assert!(ok, "disk cache hot-swap must never flash a black frame");
        let cid = out.cover_id;
        nsc_end_frame();
        let _ = nsc_next_frame_us(cid);

        let names = list_dir_names(&disk_dir);
        let ready: Vec<&String> = names
            .iter()
            .filter(|n| n.starts_with("nsc-") && n.ends_with("-v1.mp4"))
            .collect();
        let temps: Vec<&String> = names
            .iter()
            .filter(|n| n.starts_with(".nsc-tmp."))
            .collect();
        if ready.len() == 1 && temps.is_empty() && cid != disk_first.cover_id {
            cached_name = Some(ready[0].clone());
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let cached_name = cached_name.expect("expected finalized nsc-*-v1.mp4 and hot-swap");
    let cached_path = disk_dir.join(&cached_name);
    let probe = ffprobe_stream_kv(&cached_path, "stream=codec_name,pix_fmt,has_b_frames");
    assert_eq!(probe.get("codec_name").map(String::as_str), Some("h264"));
    assert_eq!(probe.get("pix_fmt").map(String::as_str), Some("yuv420p"));
    assert_eq!(probe.get("has_b_frames").map(String::as_str), Some("0"));
    let sps_probe = noshare_cover::media::video::demux::probe(&cached_path)
        .expect("demux::probe optimized disk cache");
    assert_eq!(sps_probe.bit_depth, 8);
    assert!(sps_probe.chroma_420);
    assert_eq!(sps_probe.max_ref_frames, Some(1));
    assert_eq!(sps_probe.max_dpb_frames, Some(1));
    assert!(!sps_probe.has_b_frames);

    // Evict all live covers & RAM cache, then re-open -> must hit disk cache directly (0 re-encode).
    let _ = nsc_gc(true);
    let gc_deadline = Instant::now() + Duration::from_secs(3);
    while nsc_gc(false) && Instant::now() < gc_deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    let reused = resolve_cover(&high10_small, (0, 0), Some("1"), Duration::from_secs(5))
        .expect("disk cache hit after gc");
    assert_eq!((reused.width, reused.height), (64, 36));
    assert_rgb_near(
        reused.sample_rgb(32, 18),
        [TARGET_R, TARGET_G, TARGET_B],
        8,
        "disk cache reuse",
    );
    let reuse_end = Instant::now() + Duration::from_millis(150);
    while Instant::now() < reuse_end {
        nsc_begin_frame();
        assert!(unsafe { nsc_resolve(&raw const req_small, &raw mut out) });
        assert_eq!(
            out.cover_id, reused.cover_id,
            "disk cache hit must not trigger redundant hot-swap"
        );
        nsc_end_frame();
        std::thread::sleep(Duration::from_millis(15));
    }
    assert_eq!(list_dir_names(&disk_dir), vec![cached_name]);

    // 4. Baked `fps` cap in optimizer (`max_fps = 15` on 60fps clip -> ~15fps H.264 refs=1).
    sess.apply_cpu_settings_full(true, true, 1.0, 15, true, fps_dir.to_str().unwrap());
    let fps_first = resolve_cover(&clip_60fps, (0, 0), Some("1"), Duration::from_secs(5))
        .expect("60fps clip with optimize + max_fps=15");
    assert_eq!((fps_first.width, fps_first.height), (64, 36));

    let c_60 = CString::new(clip_60fps.to_str().unwrap()).unwrap();
    let req_60 = NscPlayRequest {
        rule_path: c_60.as_ptr(),
        rule_speed: null(),
        rule_loop: c_loop.as_ptr(),
        width: 0,
        height: 0,
        rule_fps: null(),
    };
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut fps_cached: Option<PathBuf> = None;
    while Instant::now() < deadline {
        nsc_begin_frame();
        assert!(unsafe { nsc_resolve(&raw const req_60, &raw mut out) });
        let cid = out.cover_id;
        nsc_end_frame();
        let _ = nsc_next_frame_us(cid);

        let names = list_dir_names(&fps_dir);
        let ready: Vec<&String> = names
            .iter()
            .filter(|n| n.starts_with("nsc-") && n.ends_with("-v1.mp4"))
            .collect();
        let temps: Vec<&String> = names
            .iter()
            .filter(|n| n.starts_with(".nsc-tmp."))
            .collect();
        if ready.len() == 1 && temps.is_empty() {
            fps_cached = Some(fps_dir.join(ready[0]));
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let fps_cached = fps_cached.expect("expected baked-fps nsc-*-v1.mp4 in fps_dir");
    let fps_probe = ffprobe_stream_kv(
        &fps_cached,
        "stream=codec_name,pix_fmt,has_b_frames,r_frame_rate",
    );
    assert_eq!(
        fps_probe.get("codec_name").map(String::as_str),
        Some("h264")
    );
    assert_eq!(
        fps_probe.get("pix_fmt").map(String::as_str),
        Some("yuv420p")
    );
    assert_eq!(fps_probe.get("has_b_frames").map(String::as_str), Some("0"));
    let fps_sps = noshare_cover::media::video::demux::probe(&fps_cached)
        .expect("demux::probe baked-fps disk cache");
    assert_eq!(fps_sps.bit_depth, 8);
    assert!(fps_sps.chroma_420);
    assert_eq!(fps_sps.max_ref_frames, Some(1));
    assert_eq!(fps_sps.max_dpb_frames, Some(1));
    assert!(!fps_sps.has_b_frames);
    let baked_fps = parse_rate_ratio(fps_probe.get("r_frame_rate").expect("r_frame_rate present"));
    assert!(
        (14.0..=16.0).contains(&baked_fps),
        "expected optimizer to bake ~15fps (got {baked_fps})"
    );
    assert!(drain_notification().is_none());

    drop(sess);
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// 7. Missing-Library Graceful Degradation & Worker/Child Teardown (Subproc)
// ---------------------------------------------------------------------------

#[test]
fn missing_library_env_override_degrades_gracefully() {
    if let Ok(case) = std::env::var("NSC_SUBPROC_CASE") {
        let Some(fx) = fixtures() else { return };
        let sess = FfiSession::start(true);
        match case.as_str() {
            "avcodec" => {
                // Wave 4 unified CPU decode onto libavcodec alone: explicit bad path must
                // report a clean error mentioning libavcodec across every codec without panicking.
                for name in [
                    "h264_bt709_tv.mp4",
                    "hevc_main8.mp4",
                    "vp9_p0.webm",
                    "av1_main8.mp4",
                ] {
                    let Some(path) = require_clip(fx, name) else {
                        continue;
                    };
                    let Err(err) = resolve_cover(&path, (0, 0), None, Duration::from_secs(5))
                    else {
                        panic!("bad NOSHARE_COVER_AVCODEC must fail on {name}");
                    };
                    assert!(
                        err.to_ascii_lowercase().contains("libavcodec"),
                        "expected libavcodec error on {name}, got: {err}"
                    );
                }
            }
            "ffmpeg_bin" => {
                // Missing `ffmpeg` CLI with `optimize = true` must silently fall back to normal
                // libavcodec playback with zero error notifications or crashes.
                sess.apply_cpu_settings_full(true, true, 1.0, 0, true, "");
                if let Some(high10) = require_clip(fx, "h264_high10.mp4") {
                    let f = resolve_cover(&high10, (0, 0), Some("1"), Duration::from_secs(5))
                        .expect("missing ffmpeg CLI must fall back cleanly to libavcodec");
                    assert_eq!((f.width, f.height), (64, 36));
                    assert_rgb_near(
                        f.sample_rgb(32, 18),
                        [TARGET_R, TARGET_G, TARGET_B],
                        8,
                        "missing ffmpeg binary fallback",
                    );
                    std::thread::sleep(Duration::from_millis(80));
                    assert!(
                        drain_notification().is_none(),
                        "missing ffmpeg binary must not spam user notifications"
                    );
                }
            }
            other => panic!("unknown NSC_SUBPROC_CASE={other}"),
        }
        return;
    }

    let Some(fx) = fixtures() else { return };
    let exe = std::env::current_exe().expect("current_exe");

    let subcases: &[(&str, &[(&str, &str)])] = &[
        (
            "avcodec",
            &[("NOSHARE_COVER_AVCODEC", "/nonexistent/libavcodec.so.99")],
        ),
        (
            "ffmpeg_bin",
            &[("NOSHARE_COVER_FFMPEG", "/nonexistent/ffmpeg-missing")],
        ),
    ];

    for (case, envs) in subcases {
        let mut cmd = Command::new(&exe);
        cmd.args([
            "--exact",
            "missing_library_env_override_degrades_gracefully",
            "--test-threads=1",
            "--nocapture",
        ])
        .env("NSC_SUBPROC_CASE", case)
        .env("NSC_SUBPROC_FIXTURES", &fx.dir);
        for (k, v) in *envs {
            cmd.env(k, v);
        }
        let out = cmd.output().expect("spawn missing-lib child");
        assert!(
            out.status.success(),
            "missing-lib subcase '{case}' failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }
}

fn task_threads() -> Vec<String> {
    let Ok(rd) = std::fs::read_dir("/proc/self/task") else {
        return Vec::new();
    };
    rd.filter_map(Result::ok)
        .map(|e| {
            std::fs::read_to_string(e.path().join("comm"))
                .map(|s| s.trim().to_owned())
                .unwrap_or_default()
        })
        .collect()
}

fn direct_child_pids() -> Vec<u32> {
    let Ok(rd) = std::fs::read_dir("/proc/self/task") else {
        return Vec::new();
    };
    let mut pids = Vec::new();
    for entry in rd.filter_map(Result::ok) {
        if let Ok(text) = std::fs::read_to_string(entry.path().join("children")) {
            for tok in text.split_whitespace() {
                if let Ok(pid) = tok.parse::<u32>() {
                    pids.push(pid);
                }
            }
        }
    }
    pids
}

#[test]
fn optimize_shutdown_reaps_ffmpeg_children_and_threads() {
    if std::env::var_os("NSC_SUBPROC_OPT_SHUTDOWN").is_some() {
        let Some(fx) = fixtures() else { return };
        let Some(big) = require_clip(fx, "h264_high10_512x288.mp4") else {
            return;
        };
        let Some(clip_60) = require_clip(fx, "h264_60fps.mp4") else {
            return;
        };

        let baseline_threads = task_threads();
        assert!(
            !baseline_threads.iter().any(|t| t.starts_with("noshare")),
            "unexpected pre-existing noshare threads: {baseline_threads:?}"
        );
        assert!(
            direct_child_pids().is_empty(),
            "unexpected pre-existing child processes: {:?}",
            direct_child_pids()
        );

        {
            let sess = FfiSession::start(true);
            sess.apply_cpu_settings_full(true, true, 1.0, 15, true, "");
            // Prewarm + resolve two clips that trigger background `ffmpeg` optimization,
            // then drop FfiSession immediately (`nsc_shutdown`) while transcode may be mid-flight.
            let c_60 = CString::new(clip_60.to_str().unwrap()).unwrap();
            let prewarm_req = NscPlayRequest {
                rule_path: c_60.as_ptr(),
                rule_speed: null(),
                rule_loop: null(),
                width: 0,
                height: 0,
                rule_fps: null(),
            };
            unsafe { nsc_prewarm(&raw const prewarm_req) };
            let f = resolve_cover(&big, (0, 0), Some("1"), Duration::from_secs(5))
                .expect("decode high10_512x288 before shutdown");
            assert_eq!((f.width, f.height), (512, 288));
        }

        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let now_threads = task_threads();
            let leftover_nsc: Vec<&String> = now_threads
                .iter()
                .filter(|t| t.starts_with("noshare"))
                .collect();
            let children = direct_child_pids();
            if leftover_nsc.is_empty()
                && now_threads.len() <= baseline_threads.len()
                && children.is_empty()
            {
                return;
            }
            if Instant::now() >= deadline {
                panic!(
                    "optimizer shutdown leaked threads/children: baseline_threads={} ({baseline_threads:?}), now_threads={} ({now_threads:?}), children={children:?}",
                    baseline_threads.len(),
                    now_threads.len()
                );
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    let Some(fx) = fixtures() else { return };
    let exe = std::env::current_exe().expect("current_exe");
    let out = Command::new(exe)
        .args([
            "--exact",
            "optimize_shutdown_reaps_ffmpeg_children_and_threads",
            "--test-threads=1",
            "--nocapture",
        ])
        .env("NSC_SUBPROC_OPT_SHUTDOWN", "1")
        .env("NSC_SUBPROC_FIXTURES", &fx.dir)
        .output()
        .expect("spawn opt-shutdown child");
    assert!(
        out.status.success(),
        "opt-shutdown child failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

#[test]
fn worker_threads_reaped_after_shutdown() {
    if std::env::var_os("NSC_SUBPROC_THREADS").is_some() {
        let Some(fx) = fixtures() else { return };
        let Some(clip) = require_clip(fx, "h264_high10.mp4") else {
            return;
        };

        let baseline = task_threads();
        assert!(
            !baseline.iter().any(|t| t.starts_with("noshare")),
            "unexpected pre-existing noshare threads: {baseline:?}"
        );

        {
            let _sess = FfiSession::start(true);
            let f = resolve_cover(&clip, (0, 0), Some("1"), Duration::from_secs(5))
                .expect("decode video cover");
            assert_eq!((f.width, f.height), (64, 36));
            // Trigger idle GC and reap close workers once
            let _ = nsc_gc(true);
            let gc_deadline = Instant::now() + Duration::from_secs(3);
            while nsc_gc(false) && Instant::now() < gc_deadline {
                std::thread::sleep(Duration::from_millis(5));
            }
            assert!(!nsc_gc(false), "nsc_gc did not finish reaping workers");

            // Re-open live video cover right before nsc_shutdown() runs on Drop
            let f2 = resolve_cover(&clip, (0, 0), Some("1"), Duration::from_secs(5))
                .expect("re-open video cover");
            assert_eq!((f2.width, f2.height), (64, 36));
        }

        // Wait briefly for kernel task table to reflect joined pthreads
        let deadline = Instant::now() + Duration::from_secs(1);
        loop {
            let now = task_threads();
            let leftover_nsc: Vec<&String> =
                now.iter().filter(|t| t.starts_with("noshare")).collect();
            if leftover_nsc.is_empty() && now.len() <= baseline.len() {
                return;
            }
            if Instant::now() >= deadline {
                panic!(
                    "worker threads leaked after nsc_shutdown: baseline={} ({baseline:?}), after={} ({now:?})",
                    baseline.len(),
                    now.len()
                );
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    let Some(fx) = fixtures() else { return };
    let exe = std::env::current_exe().expect("current_exe");
    let out = Command::new(exe)
        .args([
            "--exact",
            "worker_threads_reaped_after_shutdown",
            "--test-threads=1",
            "--nocapture",
        ])
        .env("NSC_SUBPROC_THREADS", "1")
        .env("NSC_SUBPROC_FIXTURES", &fx.dir)
        .output()
        .expect("spawn thread-reap child");
    assert!(
        out.status.success(),
        "thread-reap child failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}
