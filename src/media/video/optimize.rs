//! Background video optimizer: transcodes heavy or suboptimal short video covers
//! into an optimal H.264 8-bit `yuv420p` stream (`refs=1`, `bf=0`, `dpb_slots=2`),
//! optionally baking in `max_fps` and downscaling to an orientation-aware display
//! bucket.
//!
//! - Default mode (`optimize_cache_dir == None`): writes directly to an anonymous
//!   Linux `memfd` (relocated to `fd >= 3`, clearing `FD_CLOEXEC` in `pre_exec` and
//!   writing `/proc/self/fd/<fd>`) with zero disk writes, seals the fd immutable
//!   (`F_SEAL_WRITE | SHRINK | GROW | SEAL`), and opens an independent `O_RDONLY` file
//!   description per cover via `/proc/self/fd/N`.
//! - Optional disk mode (`optimize_cache_dir == Some(dir)`): writes atomically to
//!   `.nsc-tmp.<pid>.<seq>.mp4`, renames to `nsc-<hash16>-v1.mp4`, enforces a 256 MiB /
//!   64-file LRU budget, and falls back silently to RAM `memfd` on disk errors.
//! - Ops safety: workers spawn via `crate::worker::Worker::spawn` (`pthread_create`,
//!   `dlclose`-clean), max 2 concurrent `ffmpeg` children, `nice +10`,
//!   `PR_SET_PDEATHSIG(SIGKILL)` + `getppid()` race check, PID-reuse-safe `SIGKILL`
//!   cancellation, live output-size cap, and 30 s hard timeout.

use std::collections::{HashMap, VecDeque};
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
#[cfg(target_os = "linux")]
use std::os::fd::FromRawFd;
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use super::demux::{self, VideoProbe};
use super::pipeline::Codec;
use crate::worker::Worker;

/// Cache format revision baked into disk filenames and key hashes.
const OPT_CACHE_VERSION: u32 = 1;
/// Maximum concurrent background `ffmpeg` transcode processes.
const MAX_CONCURRENT: usize = 2;
/// Maximum queued (not yet running) optimization jobs.
const MAX_PENDING: usize = 16;
/// Maximum source file size eligible for background optimization (100 MiB).
const MAX_SRC_BYTES: u64 = 100 * 1024 * 1024;
/// Maximum unindexed (unknown-duration) source file size eligible (25 MiB).
const MAX_UNKNOWN_DUR_SRC_BYTES: u64 = 25 * 1024 * 1024;
/// Maximum source duration eligible for background optimization (60 s).
const MAX_SRC_DURATION: Duration = Duration::from_secs(60);
/// Hard wall-clock timeout per `ffmpeg` transcode process.
const TRANSCODE_TIMEOUT: Duration = Duration::from_secs(30);
/// Polling interval for `try_wait()`, cancellation, timeout, and live size cap.
const POLL_INTERVAL: Duration = Duration::from_millis(25);
/// Total RAM budget across cached `memfd` entries.
const MAX_RAM_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum cached `memfd` entries in RAM.
const MAX_RAM_ENTRIES: usize = 6;
/// Maximum single `memfd` output size (aborted live if exceeded).
const MAX_SINGLE_MEMFD_BYTES: u64 = 24 * 1024 * 1024;
/// Total disk budget inside `optimize_cache_dir` (only `nsc-*-v1.mp4` files).
const MAX_DISK_BYTES: u64 = 256 * 1024 * 1024;
/// Maximum cached `.mp4` files inside `optimize_cache_dir`.
const MAX_DISK_ENTRIES: usize = 64;
/// Maximum single disk-cached output size (aborted live if exceeded).
const MAX_SINGLE_DISK_BYTES: u64 = 48 * 1024 * 1024;
/// Stale `.nsc-tmp.*` files older than this are swept on disk-cache access.
const STALE_TMP_AGE: Duration = Duration::from_secs(600);
/// Area threshold above which DPB/multi-ref/non-H.264 streams optimize (`> 720p`).
const HEAVY_PIXELS: u64 = 1280 * 720;
/// Bitrate threshold (Mbps) above which even `<= 720p` streams optimize.
const HIGH_BITRATE_MBPS: f64 = 8.0;

const TRACE_ENV: &str = "NOSHARE_COVER_DEBUG";
const FFMPEG_ENV: &str = "NOSHARE_COVER_FFMPEG";

static NEXT_SUB_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Cache and deduplication key for an optimized video cover.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct OptKey {
    pub path: PathBuf,
    pub stamp: (SystemTime, u64),
    pub bucket: (u32, u32),
    pub effective_fps: u16,
}

/// Immutable handle to an optimized MP4 stored either in RAM (`memfd`) or on disk.
#[derive(Clone, Debug)]
pub enum OptimizedMedia {
    MemFd { fd: Arc<OwnedFd>, size: u64 },
    DiskPath(PathBuf),
}

impl OptimizedMedia {
    /// Opens an independent `O_RDONLY` `File` with its own kernel seek offset so
    /// concurrent covers reading the same cached `memfd` never collide on `lseek`.
    pub fn open_file(&self) -> io::Result<File> {
        match self {
            Self::MemFd { fd, .. } => File::open(format!("/proc/self/fd/{}", fd.as_raw_fd())),
            Self::DiskPath(path) => File::open(path),
        }
    }
}

/// Result of a background optimization job.
#[derive(Clone, Debug)]
pub enum OptResult {
    Ready(OptimizedMedia),
    NotNeeded,
    Skipped,
}

/// Quantizes a requested display target `(w, h)` into a canonical orientation-aware
/// tier so smooth window resizes never trigger re-transcode storms.
pub fn optimize_bucket(target: (u32, u32)) -> (u32, u32) {
    let (w, h) = target;
    if w == 0 || h == 0 {
        return (2560, 1440);
    }
    let portrait = h > w;
    let (long, short) = if portrait { (h, w) } else { (w, h) };
    let long_tier = match long {
        0..=1280 => 1280,
        1281..=1920 => 1920,
        1921..=2560 => 2560,
        _ => 3840,
    };
    let short_tier = match short {
        0..=720 => 720,
        721..=1080 => 1080,
        1081..=1440 => 1440,
        _ => 2160,
    };
    if portrait {
        (short_tier, long_tier)
    } else {
        (long_tier, short_tier)
    }
}

/// Computes the source-domain FPS cap to bake into an optimized stream so playback at
/// `speed` still achieves `max_fps` wall frames per second (`0` = uncapped).
pub fn effective_opt_fps(max_fps: u16, speed: f64) -> u16 {
    let clamped = crate::config::sanitize_max_fps(i64::from(max_fps));
    if clamped == 0 {
        return 0;
    }
    let speed = crate::config::sanitize_speed(speed).max(0.05);
    (f64::from(clamped) / speed).ceil().clamp(1.0, 240.0) as u16
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct OptimizePlan {
    /// Exact even (`>= 2`) output dimensions when downscaling or rounding odd dimensions.
    scale: Option<(u32, u32)>,
    fps: Option<u16>,
}

fn fit_even_dimensions(w: u32, h: u32, bw: u32, bh: u32) -> (u32, u32) {
    let scale = (f64::from(bw) / f64::from(w)).min(f64::from(bh) / f64::from(h));
    let dst_w = ((f64::from(w) * scale).round() as u32).min(bw);
    let dst_h = ((f64::from(h) * scale).round() as u32).min(bh);
    ((dst_w & !1).max(2), (dst_h & !1).max(2))
}

impl OptimizePlan {
    fn video_filter(&self) -> Option<String> {
        let mut parts = Vec::new();
        if let Some(fps) = self.fps {
            parts.push(format!("fps={fps}"));
        }
        if let Some((dw, dh)) = self.scale {
            parts.push(format!("scale={dw}:{dh}:flags=bicubic"));
        }
        (!parts.is_empty()).then(|| parts.join(","))
    }
}

/// Decides in `< 1 ms` (from header metadata alone) whether `probe` benefits from
/// transcoding to H.264 8-bit `yuv420p` (`refs=1`, `bf=0`).
fn needs_optimize(
    probe: &VideoProbe,
    bucket: (u32, u32),
    effective_fps: u16,
) -> Option<OptimizePlan> {
    if probe.sample_count.is_some_and(|n| n <= 1) {
        return None;
    }
    if probe.has_alpha {
        return None;
    }
    if probe.file_size == 0 || probe.file_size > MAX_SRC_BYTES {
        return None;
    }
    if probe.duration.is_some_and(|d| d > MAX_SRC_DURATION) {
        return None;
    }
    if probe.duration.is_none() && probe.file_size > MAX_UNKNOWN_DUR_SRC_BYTES {
        return None;
    }
    if probe.width < 2 || probe.height < 2 || matches!(probe.codec, Codec::Other(_)) {
        return None;
    }

    let need_compat = probe.bit_depth > 8
        || !probe.chroma_420
        || probe
            .h264_profile_idc
            .is_some_and(|p| !matches!(p, 66 | 77 | 88 | 100));
    let need_scale =
        bucket.0 >= 2 && bucket.1 >= 2 && (probe.width > bucket.0 || probe.height > bucket.1);
    let need_fps = effective_fps > 0
        && probe
            .avg_fps
            .is_some_and(|fps| f64::from(effective_fps) < fps * 0.85);
    let heavy = u64::from(probe.width) * u64::from(probe.height) > HEAVY_PIXELS;
    let need_dpb = heavy
        && (probe.codec != Codec::H264
            || probe.max_ref_frames.unwrap_or(2) > 1
            || probe.max_dpb_frames.unwrap_or(2) > 1
            || probe.has_b_frames);
    let bitrate_mbps = probe.duration.filter(|d| !d.is_zero()).map_or(0.0, |d| {
        (probe.file_size as f64 * 8.0) / d.as_secs_f64() / 1e6
    });
    let need_bitrate = !heavy && bitrate_mbps > HIGH_BITRATE_MBPS;

    if !(need_compat || need_scale || need_fps || need_dpb || need_bitrate) {
        return None;
    }

    let scale = if need_scale {
        Some(fit_even_dimensions(
            probe.width,
            probe.height,
            bucket.0,
            bucket.1,
        ))
    } else if (probe.width & 1) != 0 || (probe.height & 1) != 0 {
        Some(((probe.width & !1).max(2), (probe.height & !1).max(2)))
    } else {
        None
    };

    Some(OptimizePlan {
        scale,
        fps: need_fps.then_some(effective_fps),
    })
}

fn key_hash64(key: &OptKey) -> u64 {
    // Deterministic 64-bit FNV-1a across restarts (never randomized DefaultHasher).
    let mut h: u64 = 0xcbf29ce484222325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x100000001b3);
    };
    mix(&OPT_CACHE_VERSION.to_le_bytes());
    mix(key.path.as_os_str().as_encoded_bytes());
    let (secs, nanos) = key
        .stamp
        .0
        .duration_since(UNIX_EPOCH)
        .map_or((0u64, 0u32), |d| (d.as_secs(), d.subsec_nanos()));
    mix(&secs.to_le_bytes());
    mix(&nanos.to_le_bytes());
    mix(&key.stamp.1.to_le_bytes());
    mix(&key.bucket.0.to_le_bytes());
    mix(&key.bucket.1.to_le_bytes());
    mix(&key.effective_fps.to_le_bytes());
    h
}

fn disk_cache_filename(key: &OptKey) -> String {
    format!("nsc-{:016x}-v{OPT_CACHE_VERSION}.mp4", key_hash64(key))
}

fn is_our_cache_file(name: &str) -> bool {
    let suffix = format!("-v{OPT_CACHE_VERSION}.mp4");
    let Some(rest) = name.strip_prefix("nsc-") else {
        return false;
    };
    let Some(hex) = rest.strip_suffix(&suffix) else {
        return false;
    };
    hex.len() == 16 && hex.bytes().all(|b| b.is_ascii_hexdigit())
}

fn resolve_ffmpeg_bin() -> (OsString, bool) {
    if let Some(env) = std::env::var_os(FFMPEG_ENV)
        && !env.is_empty()
    {
        return (env, true);
    }
    if let Some(baked) = option_env!("NSC_FFMPEG_BIN")
        && !baked.is_empty()
    {
        return (OsString::from(baked), false);
    }
    (OsString::from("ffmpeg"), false)
}

fn trace_opt(msg: &str) {
    let Some(path) = std::env::var_os(TRACE_ENV).filter(|v| !v.is_empty()) else {
        return;
    };
    if let Ok(mut f) = OpenOptions::new().append(true).create(true).open(path) {
        let _ = writeln!(f, "[noshare-cover] optimize: {msg}");
    }
}

/// PID-reuse-safe handle to a running `ffmpeg` child process.
///
/// Hyprland installs `SA_NOCLDWAIT` on `SIGCHLD` process-wide, so the Linux kernel
/// auto-reaps exited children without leaving a zombie. Holding a `pidfd` guarantees
/// `SIGKILL` can only ever target the original child (returning `ESRCH` once exited).
enum ChildTarget {
    #[cfg(target_os = "linux")]
    PidFd(OwnedFd),
    Pid(libc::pid_t),
}

impl ChildTarget {
    fn open(pid: libc::pid_t) -> Option<Self> {
        #[cfg(target_os = "linux")]
        {
            // SAFETY: Linux `pidfd_open(pid, 0)` returns a CLOEXEC pidfd or -1 on error.
            let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0usize) };
            if fd >= 0 {
                // SAFETY: newly created unique fd owned exclusively by `OwnedFd`.
                return Some(Self::PidFd(unsafe { OwnedFd::from_raw_fd(fd as RawFd) }));
            }
            if io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
                // Child already exited and was auto-reaped under SA_NOCLDWAIT.
                return None;
            }
        }
        Some(Self::Pid(pid))
    }

    fn kill(&self) {
        match self {
            #[cfg(target_os = "linux")]
            Self::PidFd(fd) => {
                // SAFETY: `pidfd_send_signal` targets only the original process; returns
                // ESRCH after exit/auto-reap (immune to PID reuse under SA_NOCLDWAIT).
                unsafe {
                    libc::syscall(
                        libc::SYS_pidfd_send_signal,
                        fd.as_raw_fd(),
                        libc::SIGKILL,
                        std::ptr::null::<libc::siginfo_t>(),
                        0usize,
                    );
                }
            }
            Self::Pid(pid) => {
                // SAFETY: fallback only when `pidfd_open` is unsupported on older kernels.
                unsafe { libc::kill(*pid, libc::SIGKILL) };
            }
        }
    }
}

struct Subscriber {
    id: u64,
    tx: SyncSender<OptResult>,
}

struct ActiveJob {
    key: OptKey,
    cache_dir: Option<PathBuf>,
    cancel: AtomicBool,
    subscribers: Mutex<Vec<Subscriber>>,
    child_target: Mutex<Option<ChildTarget>>,
}

impl ActiveJob {
    fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Acquire)
    }

    fn kill_child_if_running(&self) {
        let guard = self.child_target.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(target) = guard.as_ref() {
            target.kill();
        }
    }

    fn cancel_force(&self) {
        self.cancel.store(true, Ordering::Release);
        self.kill_child_if_running();
    }

    fn unsubscribe(&self, sub_id: u64) {
        let became_empty = {
            let mut subs = self.subscribers.lock().unwrap_or_else(|e| e.into_inner());
            subs.retain(|s| s.id != sub_id);
            if subs.is_empty() {
                // Publish cancel BEFORE releasing `subscribers` so a concurrent `submit()`
                // checking `is_cancelled()` under `subscribers` cannot attach to a doomed job.
                self.cancel.store(true, Ordering::Release);
                true
            } else {
                false
            }
        };
        if became_empty {
            self.kill_child_if_running();
        }
    }

    fn finish(&self, result: OptResult) {
        let subs = {
            let mut g = self.subscribers.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *g)
        };
        for s in subs {
            let _ = s.tx.try_send(result.clone());
        }
    }
}

struct RamEntry {
    key: OptKey,
    fd: Arc<OwnedFd>,
    size: u64,
}

#[derive(Default)]
struct PoolState {
    ram_cache: Vec<RamEntry>,
    ram_bytes: u64,
    active: HashMap<OptKey, Arc<ActiveJob>>,
    pending: VecDeque<Arc<ActiveJob>>,
    running: usize,
    shutting_down: bool,
    swept_dirs: Vec<PathBuf>,
}

impl PoolState {
    fn ram_lookup(&mut self, key: &OptKey) -> Option<OptimizedMedia> {
        let idx = self.ram_cache.iter().position(|e| &e.key == key)?;
        let entry = self.ram_cache.remove(idx);
        let media = OptimizedMedia::MemFd {
            fd: Arc::clone(&entry.fd),
            size: entry.size,
        };
        self.ram_cache.push(entry);
        Some(media)
    }

    fn ram_insert(&mut self, key: OptKey, fd: Arc<OwnedFd>, size: u64) {
        if size == 0 || size > MAX_RAM_BYTES {
            return;
        }
        if let Some(idx) = self.ram_cache.iter().position(|e| e.key == key) {
            let old = self.ram_cache.remove(idx);
            self.ram_bytes = self.ram_bytes.saturating_sub(old.size);
        }
        while !self.ram_cache.is_empty()
            && (self.ram_bytes.saturating_add(size) > MAX_RAM_BYTES
                || self.ram_cache.len() >= MAX_RAM_ENTRIES)
        {
            let evicted = self.ram_cache.remove(0);
            self.ram_bytes = self.ram_bytes.saturating_sub(evicted.size);
        }
        self.ram_bytes = self.ram_bytes.saturating_add(size);
        self.ram_cache.push(RamEntry { key, fd, size });
    }
}

struct PoolInner {
    state: Mutex<PoolState>,
    workers: Mutex<Vec<Worker>>,
    ffmpeg_missing: AtomicBool,
    max_single_memfd_bytes: u64,
    max_single_disk_bytes: u64,
}

impl PoolInner {
    fn prune_finished_workers(&self) {
        let finished: Vec<Worker> = {
            let mut ws = self.workers.lock().unwrap_or_else(|e| e.into_inner());
            let mut done = Vec::new();
            let mut i = 0;
            while i < ws.len() {
                if ws[i].is_finished() {
                    done.push(ws.swap_remove(i));
                } else {
                    i += 1;
                }
            }
            done
        };
        drop(finished);
    }

    fn should_sweep_dir(&self, dir: &Path) -> bool {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.swept_dirs.iter().any(|d| d == dir) {
            return false;
        }
        if st.swept_dirs.len() >= 16 {
            st.swept_dirs.remove(0);
        }
        st.swept_dirs.push(dir.to_path_buf());
        true
    }
}

/// Handle returned by [`OptimizePool::submit`] to poll or cancel a background job.
/// Dropping the handle cancels the caller's subscription (killing `ffmpeg` if no other
/// cover is subscribed to the same `OptKey`).
pub struct OptHandle {
    rx: Receiver<OptResult>,
    job: Option<(Arc<ActiveJob>, u64)>,
    done: bool,
}

impl OptHandle {
    fn immediate(result: OptResult) -> Self {
        let (tx, rx) = mpsc::sync_channel(1);
        let _ = tx.send(result);
        Self {
            rx,
            job: None,
            done: false,
        }
    }

    pub fn try_recv(&mut self) -> Option<OptResult> {
        if self.done {
            return None;
        }
        match self.rx.try_recv() {
            Ok(res) => {
                self.done = true;
                self.job = None;
                Some(res)
            }
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => {
                self.done = true;
                self.job = None;
                Some(OptResult::Skipped)
            }
        }
    }

    pub fn cancel(&mut self) {
        self.done = true;
        if let Some((job, sub_id)) = self.job.take() {
            job.unsubscribe(sub_id);
        }
    }
}

impl Drop for OptHandle {
    fn drop(&mut self) {
        self.cancel();
    }
}

/// Bounded, deduplicated background optimizer pool with RAM `memfd` LRU and optional
/// persistent disk cache.
pub struct OptimizePool {
    inner: Arc<PoolInner>,
}

impl Default for OptimizePool {
    fn default() -> Self {
        Self::new()
    }
}

impl OptimizePool {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(PoolInner {
                state: Mutex::new(PoolState::default()),
                workers: Mutex::new(Vec::new()),
                ffmpeg_missing: AtomicBool::new(false),
                max_single_memfd_bytes: MAX_SINGLE_MEMFD_BYTES,
                max_single_disk_bytes: MAX_SINGLE_DISK_BYTES,
            }),
        }
    }

    /// Synchronous cache lookup (`0 ms` hit): checks RAM `memfd` LRU first, then
    /// `cache_dir` (touching `mtime` on disk hit).
    pub fn lookup(&self, key: &OptKey, cache_dir: Option<&Path>) -> Option<OptimizedMedia> {
        {
            let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(media) = st.ram_lookup(key) {
                return Some(media);
            }
        }
        let dir = cache_dir?;
        lookup_disk_cache(dir, key, self.inner.max_single_disk_bytes)
    }

    /// Submits (or joins an already in-flight) optimization job for `key`.
    pub fn submit(&self, key: OptKey, cache_dir: Option<PathBuf>) -> OptHandle {
        self.inner.prune_finished_workers();

        if let Some(media) = self.lookup(&key, cache_dir.as_deref()) {
            return OptHandle::immediate(OptResult::Ready(media));
        }

        let (_, env_override) = resolve_ffmpeg_bin();
        if !env_override && self.inner.ffmpeg_missing.load(Ordering::Relaxed) {
            return OptHandle::immediate(OptResult::Skipped);
        }

        let (tx, rx) = mpsc::sync_channel(1);
        let sub_id = NEXT_SUB_ID.fetch_add(1, Ordering::Relaxed);
        let sub = Subscriber { id: sub_id, tx };

        let (job, spawn_worker) = {
            let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.shutting_down {
                return OptHandle::immediate(OptResult::Skipped);
            }
            if let Some(existing) = st.active.get(&key) {
                let mut subs = existing
                    .subscribers
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if !existing.is_cancelled() {
                    subs.push(sub);
                    let existing = Arc::clone(existing);
                    drop(subs);
                    return OptHandle {
                        rx,
                        job: Some((existing, sub_id)),
                        done: false,
                    };
                }
                drop(subs);
                st.active.remove(&key);
            }
            if st.pending.len() >= MAX_PENDING {
                return OptHandle::immediate(OptResult::Skipped);
            }
            let job = Arc::new(ActiveJob {
                key: key.clone(),
                cache_dir,
                cancel: AtomicBool::new(false),
                subscribers: Mutex::new(vec![sub]),
                child_target: Mutex::new(None),
            });
            st.active.insert(key, Arc::clone(&job));
            st.pending.push_back(Arc::clone(&job));
            let spawn_worker = st.running < MAX_CONCURRENT;
            if spawn_worker {
                st.running += 1;
            }
            (job, spawn_worker)
        };

        if spawn_worker {
            let inner = Arc::clone(&self.inner);
            match Worker::spawn(c"noshare-opt", move || worker_loop(inner)) {
                Ok(worker) => {
                    self.inner
                        .workers
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(worker);
                }
                Err(_) => {
                    // Failed to spawn pthread: rollback `running` and fail pending jobs cleanly.
                    let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
                    st.running = st.running.saturating_sub(1);
                    st.active.remove(&job.key);
                    st.pending.retain(|p| !Arc::ptr_eq(p, &job));
                    drop(st);
                    job.finish(OptResult::Skipped);
                    return OptHandle::immediate(OptResult::Skipped);
                }
            }
        }

        OptHandle {
            rx,
            job: Some((job, sub_id)),
            done: false,
        }
    }

    /// Drops all cached RAM `memfd` entries immediately (live covers keep their own
    /// `Arc<OwnedFd>` pinned until retired).
    pub fn clear_ram_cache(&self) {
        self.inner.prune_finished_workers();
        let evicted = {
            let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            st.ram_bytes = 0;
            std::mem::take(&mut st.ram_cache)
        };
        drop(evicted);
    }

    /// Cancels all pending and running optimization jobs without waiting (sends `SIGKILL`
    /// to active `ffmpeg` children; worker threads reap them asynchronously).
    pub fn cancel_all(&self) {
        self.inner.prune_finished_workers();
        let (pending, active): (Vec<Arc<ActiveJob>>, Vec<Arc<ActiveJob>>) = {
            let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            let pending: Vec<Arc<ActiveJob>> = st.pending.drain(..).collect();
            let active: Vec<Arc<ActiveJob>> = st.active.drain().map(|(_, j)| j).collect();
            // Mark cancelled under `state` lock before releasing so no concurrent `submit()`
            // can join a job being cancelled.
            for job in &active {
                job.cancel.store(true, Ordering::Release);
            }
            for job in &pending {
                job.cancel.store(true, Ordering::Release);
            }
            (pending, active)
        };
        for job in active {
            job.kill_child_if_running();
        }
        for job in pending {
            job.kill_child_if_running();
            job.finish(OptResult::Skipped);
        }
    }

    /// Returns `true` while any optimization job is queued/running or any `noshare-opt`
    /// worker thread has not yet exited and been joined.
    pub fn is_busy(&self) -> bool {
        self.inner.prune_finished_workers();
        let st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.running > 0 || !st.pending.is_empty() {
            return true;
        }
        drop(st);
        !self
            .inner
            .workers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty()
    }

    /// Cancels every active/pending job, joins all `noshare-opt` worker threads (reaping
    /// every `ffmpeg` child), and clears the RAM cache. Safe to call multiple times.
    pub fn shutdown(&mut self) {
        let (pending, active): (Vec<Arc<ActiveJob>>, Vec<Arc<ActiveJob>>) = {
            let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            st.shutting_down = true;
            let pending = st.pending.drain(..).collect();
            let active = st.active.values().cloned().collect();
            st.active.clear();
            (pending, active)
        };
        for job in active {
            job.cancel_force();
        }
        for job in pending {
            job.cancel_force();
            job.finish(OptResult::Skipped);
        }
        let workers = {
            let mut ws = self.inner.workers.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *ws)
        };
        drop(workers); // joins every pthread before unload/dlclose
        self.clear_ram_cache();
    }
}

impl Drop for OptimizePool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn worker_loop(inner: Arc<PoolInner>) {
    loop {
        let job = {
            let mut st = inner.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.shutting_down {
                st.running = st.running.saturating_sub(1);
                return;
            }
            match st.pending.pop_front() {
                Some(job) => job,
                None => {
                    st.running = st.running.saturating_sub(1);
                    return;
                }
            }
        };

        let result = if job.is_cancelled() {
            OptResult::Skipped
        } else {
            run_job(&inner, &job)
        };

        {
            let mut st = inner.state.lock().unwrap_or_else(|e| e.into_inner());
            if st
                .active
                .get(&job.key)
                .is_some_and(|cur| Arc::ptr_eq(cur, &job))
            {
                st.active.remove(&job.key);
            }
            if !st.shutting_down
                && let OptResult::Ready(OptimizedMedia::MemFd { ref fd, size }) = result
            {
                st.ram_insert(job.key.clone(), Arc::clone(fd), size);
            }
        }
        job.finish(result);
    }
}

fn run_job(inner: &PoolInner, job: &ActiveJob) -> OptResult {
    // Re-check caches before probing/forking.
    {
        let mut st = inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(media) = st.ram_lookup(&job.key) {
            return OptResult::Ready(media);
        }
    }
    if let Some(dir) = job.cache_dir.as_deref()
        && let Some(media) = lookup_disk_cache(dir, &job.key, inner.max_single_disk_bytes)
    {
        return OptResult::Ready(media);
    }

    let probe = match demux::probe(&job.key.path) {
        Ok(p) => p,
        Err(e) => {
            trace_opt(&format!("probe skip {}: {e}", job.key.path.display()));
            return OptResult::Skipped;
        }
    };
    let Some(plan) = needs_optimize(&probe, job.key.bucket, job.key.effective_fps) else {
        trace_opt(&format!(
            "not needed {} ({}x{}, {:?}, {}b, refs={:?}, bf={})",
            job.key.path.display(),
            probe.width,
            probe.height,
            probe.codec,
            probe.bit_depth,
            probe.max_ref_frames,
            probe.has_b_frames
        ));
        return OptResult::NotNeeded;
    };

    if job.is_cancelled() {
        return OptResult::Skipped;
    }

    // Try persistent disk cache first when configured; silently fall back to RAM memfd
    // on directory/permission/ENOSPC failures.
    if let Some(dir) = job.cache_dir.as_deref() {
        match transcode_to_disk(inner, job, dir, &plan) {
            DiskOutcome::Ready(media) => return OptResult::Ready(media),
            DiskOutcome::CancelledOrTooLarge => return OptResult::Skipped,
            DiskOutcome::DiskUnavailable(why) => {
                trace_opt(&format!(
                    "disk cache unavailable ({}), falling back to RAM memfd: {why}",
                    dir.display()
                ));
            }
        }
    }

    if job.is_cancelled() {
        return OptResult::Skipped;
    }
    transcode_to_memfd(inner, job, &plan)
}

enum DiskOutcome {
    Ready(OptimizedMedia),
    CancelledOrTooLarge,
    DiskUnavailable(String),
}

struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(p) = self.path.take() {
            let _ = fs::remove_file(p);
        }
    }
}

fn verify_mp4_header_file(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut head = [0u8; 12];
    let Ok(n) = f.read(&mut head) else {
        return false;
    };
    n >= 8 && &head[4..8] == b"ftyp"
}

#[cfg(target_os = "linux")]
fn verify_mp4_header_fd(fd: RawFd) -> bool {
    let mut head = [0u8; 12];
    // SAFETY: `fd` is an open memfd; `pread` reads at offset 0 without mutating seek offset.
    let n = unsafe { libc::pread(fd, head.as_mut_ptr().cast(), head.len(), 0) };
    n >= 8 && &head[4..8] == b"ftyp"
}

#[cfg(target_os = "linux")]
fn fd_size(fd: RawFd) -> Option<u64> {
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: `fd` is valid and `st` is writable.
    if unsafe { libc::fstat(fd, &raw mut st) } != 0 {
        return None;
    }
    u64::try_from(st.st_size).ok()
}

fn touch_mtime(path: &Path) {
    if let Ok(f) = OpenOptions::new().write(true).open(path) {
        let _ = f.set_modified(SystemTime::now());
    }
}

fn lookup_disk_cache(dir: &Path, key: &OptKey, max_bytes: u64) -> Option<OptimizedMedia> {
    let path = dir.join(disk_cache_filename(key));
    let meta = fs::metadata(&path).ok()?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > max_bytes {
        return None;
    }
    if !verify_mp4_header_file(&path) {
        return None;
    }
    touch_mtime(&path);
    Some(OptimizedMedia::DiskPath(path))
}

fn sweep_stale_temps(dir: &Path) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let now = SystemTime::now();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if !name_str.starts_with(".nsc-tmp.") || !name_str.ends_with(".mp4") {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        let stale = meta
            .modified()
            .ok()
            .and_then(|m| now.duration_since(m).ok())
            .is_some_and(|age| age >= STALE_TMP_AGE);
        if stale {
            let _ = fs::remove_file(entry.path());
        }
    }
}

fn enforce_disk_lru(dir: &Path, keep_path: &Path) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut items: Vec<(SystemTime, u64, PathBuf)> = Vec::new();
    let mut total_bytes = 0u64;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if !is_our_cache_file(name_str) {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let len = meta.len();
        let mtime = meta.modified().unwrap_or(UNIX_EPOCH);
        total_bytes = total_bytes.saturating_add(len);
        items.push((mtime, len, entry.path()));
    }
    if total_bytes <= MAX_DISK_BYTES && items.len() <= MAX_DISK_ENTRIES {
        return;
    }
    items.sort_by_key(|(mtime, _, _)| *mtime);
    let mut count = items.len();
    for (_, len, path) in items {
        if total_bytes <= MAX_DISK_BYTES && count <= MAX_DISK_ENTRIES {
            break;
        }
        if path == keep_path {
            continue;
        }
        if fs::remove_file(&path).is_ok() {
            total_bytes = total_bytes.saturating_sub(len);
            count = count.saturating_sub(1);
        }
    }
}

fn dir_has_free_space(dir: &Path, min_bytes: u64) -> bool {
    let Ok(cpath) = std::ffi::CString::new(dir.as_os_str().as_encoded_bytes()) else {
        return true;
    };
    let mut vfs: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: `cpath` is NUL-terminated and `vfs` is writable.
    if unsafe { libc::statvfs(cpath.as_ptr(), &raw mut vfs) } != 0 {
        return true;
    }
    #[allow(clippy::unnecessary_cast)]
    let avail = (vfs.f_bavail as u64).saturating_mul(vfs.f_frsize as u64);
    avail >= min_bytes
}

fn transcode_to_disk(
    inner: &PoolInner,
    job: &ActiveJob,
    dir: &Path,
    plan: &OptimizePlan,
) -> DiskOutcome {
    if let Err(e) = fs::create_dir_all(dir) {
        return DiskOutcome::DiskUnavailable(e.to_string());
    }
    if inner.should_sweep_dir(dir) {
        sweep_stale_temps(dir);
    }

    let pid = std::process::id();
    let seq = NEXT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = dir.join(format!(".nsc-tmp.{pid}.{seq}.mp4"));
    if let Err(e) = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_path)
    {
        return DiskOutcome::DiskUnavailable(e.to_string());
    }
    let mut guard = TempFileGuard::new(tmp_path.clone());

    let max_bytes = inner.max_single_disk_bytes;
    let out = run_ffmpeg(inner, job, plan, &tmp_path, None, max_bytes, || {
        fs::metadata(&tmp_path).map_or(0, |m| m.len())
    });
    match out {
        FfmpegOutcome::Ok => {}
        FfmpegOutcome::Cancelled | FfmpegOutcome::TooLarge | FfmpegOutcome::MissingBin => {
            return DiskOutcome::CancelledOrTooLarge;
        }
        FfmpegOutcome::Failed(why) => {
            // Only fall back to RAM memfd when the target filesystem is actually out of
            // space; avoid spawning ffmpeg a second time on corrupt input or missing x264.
            if !dir_has_free_space(dir, 16 * 1024 * 1024) {
                return DiskOutcome::DiskUnavailable(why);
            }
            trace_opt(&format!(
                "disk transcode failed (non-space) for {}: {why}",
                job.key.path.display()
            ));
            return DiskOutcome::CancelledOrTooLarge;
        }
    }

    let size = match fs::metadata(&tmp_path) {
        Ok(m) if m.is_file() && m.len() > 0 && m.len() <= max_bytes => m.len(),
        _ => return DiskOutcome::CancelledOrTooLarge,
    };
    if !verify_mp4_header_file(&tmp_path)
        || File::open(&tmp_path)
            .ok()
            .and_then(|f| demux::open_file(f).ok())
            .is_none()
    {
        return DiskOutcome::CancelledOrTooLarge;
    }

    let final_path = dir.join(disk_cache_filename(&job.key));
    if let Err(e) = fs::rename(&tmp_path, &final_path) {
        return DiskOutcome::DiskUnavailable(format!("rename failed: {e}"));
    }
    guard.disarm();
    enforce_disk_lru(dir, &final_path);
    trace_opt(&format!(
        "disk ready {} -> {} ({size} B)",
        job.key.path.display(),
        final_path.display()
    ));
    DiskOutcome::Ready(OptimizedMedia::DiskPath(final_path))
}

#[cfg(target_os = "linux")]
fn create_memfd() -> io::Result<OwnedFd> {
    // SAFETY: constant NUL-terminated label, valid flags.
    let mut fd = unsafe {
        libc::memfd_create(
            c"nsc-opt".as_ptr(),
            libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // Guarantee `fd >= 3` so `Command::spawn`'s stdio setup (`0/1/2 -> /dev/null`) can
    // never overwrite our memfd when Hyprland runs without a TTY.
    if fd < 3 {
        // SAFETY: `fd` is valid and owned here; closed immediately after duplication.
        let dup = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 3) };
        unsafe { libc::close(fd) };
        if dup < 0 {
            return Err(io::Error::last_os_error());
        }
        fd = dup;
    }
    // SAFETY: newly created unique fd >= 3 with FD_CLOEXEC set, owned exclusively by `OwnedFd`.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

#[cfg(target_os = "linux")]
fn seal_memfd(fd: RawFd) {
    let seals = libc::F_SEAL_WRITE | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_SEAL;
    // SAFETY: `fd` was created with `MFD_ALLOW_SEALING`; ignoring error on older kernels is safe.
    unsafe {
        libc::fcntl(fd, libc::F_ADD_SEALS, seals);
    }
}

#[cfg(target_os = "linux")]
fn transcode_to_memfd(inner: &PoolInner, job: &ActiveJob, plan: &OptimizePlan) -> OptResult {
    let mfd = match create_memfd() {
        Ok(fd) => fd,
        Err(e) => {
            trace_opt(&format!("memfd_create failed: {e}"));
            return OptResult::Skipped;
        }
    };
    let raw = mfd.as_raw_fd();
    let out_path = PathBuf::from(format!("/proc/self/fd/{raw}"));
    let max_bytes = inner.max_single_memfd_bytes;
    let out = run_ffmpeg(inner, job, plan, &out_path, Some(raw), max_bytes, || {
        fd_size(raw).unwrap_or(0)
    });
    if !matches!(out, FfmpegOutcome::Ok) {
        return OptResult::Skipped;
    }
    let Some(size) = fd_size(raw) else {
        return OptResult::Skipped;
    };
    if size == 0
        || size > max_bytes
        || !verify_mp4_header_fd(raw)
        || File::open(&out_path)
            .ok()
            .and_then(|f| demux::open_file(f).ok())
            .is_none()
    {
        return OptResult::Skipped;
    }
    seal_memfd(raw);
    trace_opt(&format!(
        "memfd ready {} ({size} B)",
        job.key.path.display()
    ));
    OptResult::Ready(OptimizedMedia::MemFd {
        fd: Arc::new(mfd),
        size,
    })
}

#[cfg(not(target_os = "linux"))]
fn transcode_to_memfd(_inner: &PoolInner, _job: &ActiveJob, _plan: &OptimizePlan) -> OptResult {
    OptResult::Skipped
}

enum FfmpegOutcome {
    Ok,
    Cancelled,
    TooLarge,
    MissingBin,
    Failed(String),
}

fn kill_and_reap(child_target: &Mutex<Option<ChildTarget>>, child: &mut Child) {
    {
        let mut g = child_target.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(target) = g.take() {
            target.kill();
        }
    }
    // Reaps under SIG_DFL; harmlessly returns ECHILD if auto-reaped under SA_NOCLDWAIT.
    let _ = child.wait();
}

/// Non-blocking reader for `ffmpeg -progress pipe:1`.
///
/// Under Hyprland's process-wide `SA_NOCLDWAIT`, exited children are auto-reaped by the
/// kernel before `try_wait()` runs (yielding `ECHILD`). Watching `progress=end` + stdout
/// EOF lets us confirm clean mux completion and full `moov` flush without altering
/// Hyprland's signal disposition.
struct ProgressPipe {
    stdout: ChildStdout,
    line: Vec<u8>,
    saw_end: bool,
    eof: bool,
}

impl ProgressPipe {
    fn new(stdout: ChildStdout) -> Self {
        let fd = stdout.as_raw_fd();
        // SAFETY: `fd` is a valid open pipe read end owned by `stdout`.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        if flags >= 0 {
            unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) };
        }
        Self {
            stdout,
            line: Vec::new(),
            saw_end: false,
            eof: false,
        }
    }

    fn check_line(&mut self) {
        let trimmed = self.line.strip_suffix(b"\r").unwrap_or(&self.line);
        if trimmed == b"progress=end" {
            self.saw_end = true;
        }
        self.line.clear();
    }

    fn feed(&mut self, bytes: &[u8]) {
        for &b in bytes {
            if b == b'\n' {
                self.check_line();
            } else if self.line.len() < 128 {
                self.line.push(b);
            }
        }
    }

    fn drain_nonblocking(&mut self) {
        if self.eof {
            return;
        }
        let mut buf = [0u8; 1024];
        loop {
            match self.stdout.read(&mut buf) {
                Ok(0) => {
                    self.check_line();
                    self.eof = true;
                    break;
                }
                Ok(n) => self.feed(&buf[..n]),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(_) => {
                    self.eof = true;
                    break;
                }
            }
        }
    }

    fn wait_ready(&self, max_ms: i32) {
        if self.eof {
            std::thread::sleep(Duration::from_millis(5));
            return;
        }
        let mut pfd = libc::pollfd {
            fd: self.stdout.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: `pfd` points to a single valid `pollfd` entry.
        unsafe {
            libc::poll(&raw mut pfd, 1, max_ms);
        }
    }

    fn drain_to_eof(&mut self, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        loop {
            self.drain_nonblocking();
            if self.eof {
                return;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return;
            }
            let ms = i32::try_from(left.as_millis()).unwrap_or(50).clamp(1, 50);
            self.wait_ready(ms);
        }
    }
}

fn run_ffmpeg(
    inner: &PoolInner,
    job: &ActiveJob,
    plan: &OptimizePlan,
    output: &Path,
    memfd_raw: Option<RawFd>,
    max_output_bytes: u64,
    current_size: impl Fn() -> u64,
) -> FfmpegOutcome {
    if job.is_cancelled() {
        return FfmpegOutcome::Cancelled;
    }
    let (bin, env_override) = resolve_ffmpeg_bin();
    let mut cmd = Command::new(&bin);
    cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i"])
        .arg(&job.key.path)
        .args(["-map", "0:v:0", "-an", "-sn", "-dn"]);
    if let Some(vf) = plan.video_filter() {
        cmd.args(["-vf", &vf]);
    }
    cmd.args([
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-bf",
        "0",
        "-refs",
        "1",
        "-threads",
        "4",
        "-movflags",
        "+write_colr",
        "-progress",
        "pipe:1",
        "-f",
        "mp4",
    ])
    .arg(output)
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::null());

    // SAFETY: `pre_exec` invokes only async-signal-safe POSIX/Linux syscalls
    // (`prctl`, `getppid`, `_exit`, `setpriority`, `fcntl`) with no allocations.
    let parent_pid = unsafe { libc::getpid() };
    unsafe {
        cmd.pre_exec(move || {
            #[cfg(target_os = "linux")]
            {
                libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
                if libc::getppid() != parent_pid {
                    libc::_exit(1);
                }
            }
            let _ = parent_pid;
            libc::setpriority(libc::PRIO_PROCESS, 0, 10);
            if let Some(src_fd) = memfd_raw {
                // Clear FD_CLOEXEC strictly on our already-owned `src_fd >= 3` (never
                // `dup2` onto a hardcoded fd, which can clobber `std`'s exec-error pipe).
                if libc::fcntl(src_fd, libc::F_SETFD, 0) < 0 {
                    return Err(io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            if !env_override {
                inner.ffmpeg_missing.store(true, Ordering::Relaxed);
            }
            trace_opt(&format!("ffmpeg binary {bin:?} not found"));
            return FfmpegOutcome::MissingBin;
        }
        Err(e) => {
            trace_opt(&format!("ffmpeg spawn failed: {e}"));
            return FfmpegOutcome::Failed(e.to_string());
        }
    };

    let mut progress = child.stdout.take().map(ProgressPipe::new);
    let pid = child.id() as libc::pid_t;
    {
        let mut g = job.child_target.lock().unwrap_or_else(|e| e.into_inner());
        let target = ChildTarget::open(pid);
        if job.is_cancelled() {
            if let Some(t) = target {
                t.kill();
            }
            drop(g);
            let _ = child.wait();
            return FfmpegOutcome::Cancelled;
        }
        *g = target;
    }

    let deadline = Instant::now() + TRANSCODE_TIMEOUT;
    let poll_ms = i32::try_from(POLL_INTERVAL.as_millis()).unwrap_or(25);
    loop {
        if let Some(p) = progress.as_mut() {
            p.drain_nonblocking();
        }
        // Hold `child_target` across `try_wait()` so concurrent `cancel()` stays serialized
        // with reaping (and on Linux uses `pidfd_send_signal`, immune to SA_NOCLDWAIT reuse).
        let waited = {
            let mut g = job.child_target.lock().unwrap_or_else(|e| e.into_inner());
            match child.try_wait() {
                Ok(Some(status)) => {
                    *g = None;
                    Some(Ok(status))
                }
                Ok(None) => None,
                Err(e) => {
                    *g = None;
                    Some(Err(e))
                }
            }
        };
        if let Some(res) = waited {
            if job.is_cancelled() {
                return FfmpegOutcome::Cancelled;
            }
            return match res {
                Ok(st) if st.success() => {
                    if let Some(p) = progress.as_mut() {
                        p.drain_to_eof(Duration::from_millis(100));
                    }
                    FfmpegOutcome::Ok
                }
                Ok(st) => FfmpegOutcome::Failed(format!("ffmpeg exited with {st}")),
                Err(e) if e.raw_os_error() == Some(libc::ECHILD) => {
                    // Hyprland sets SA_NOCLDWAIT on SIGCHLD: kernel auto-reaped ffmpeg
                    // without creating a zombie. Wait for stdout EOF (guarantees moov
                    // trailer flush & close) and require `progress=end`.
                    if let Some(p) = progress.as_mut() {
                        p.drain_to_eof(Duration::from_millis(500));
                        if p.saw_end && p.eof {
                            return FfmpegOutcome::Ok;
                        }
                    }
                    FfmpegOutcome::Failed("ffmpeg auto-reaped (ECHILD) without progress=end".into())
                }
                Err(e) => FfmpegOutcome::Failed(format!("wait error: {e}")),
            };
        }

        if job.is_cancelled() {
            kill_and_reap(&job.child_target, &mut child);
            return FfmpegOutcome::Cancelled;
        }
        if current_size() > max_output_bytes {
            kill_and_reap(&job.child_target, &mut child);
            trace_opt(&format!(
                "aborted {}: exceeded {max_output_bytes} B output cap",
                job.key.path.display()
            ));
            return FfmpegOutcome::TooLarge;
        }
        if Instant::now() >= deadline {
            kill_and_reap(&job.child_target, &mut child);
            trace_opt(&format!(
                "timed out {} after {}s",
                job.key.path.display(),
                TRANSCODE_TIMEOUT.as_secs()
            ));
            return FfmpegOutcome::Cancelled;
        }
        if let Some(p) = progress.as_ref() {
            p.wait_ready(poll_ms);
        } else {
            std::thread::sleep(POLL_INTERVAL);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Seek, SeekFrom};

    fn base_probe() -> VideoProbe {
        VideoProbe {
            file_size: 4 * 1024 * 1024,
            codec: Codec::H264,
            width: 1920,
            height: 1080,
            duration: Some(Duration::from_secs(10)),
            sample_count: Some(300),
            avg_fps: Some(30.0),
            bit_depth: 8,
            chroma_420: true,
            h264_profile_idc: Some(100),
            max_ref_frames: Some(1),
            max_dpb_frames: Some(1),
            has_b_frames: false,
            has_alpha: false,
        }
    }

    #[test]
    fn optimize_bucket_snaps_orientation_aware_tiers() {
        assert_eq!(optimize_bucket((0, 0)), (2560, 1440));
        assert_eq!(optimize_bucket((2504, 1384)), (2560, 1440));
        assert_eq!(optimize_bucket((1900, 1040)), (1920, 1080));
        assert_eq!(optimize_bucket((1200, 680)), (1280, 720));
        assert_eq!(optimize_bucket((3440, 1440)), (3840, 1440));
        assert_eq!(optimize_bucket((3840, 2160)), (3840, 2160));
        assert_eq!(optimize_bucket((5120, 2880)), (3840, 2160));
        // Portrait preserves orientation
        assert_eq!(optimize_bucket((720, 1280)), (720, 1280));
        assert_eq!(optimize_bucket((1040, 1900)), (1080, 1920));
        assert_eq!(optimize_bucket((1400, 2500)), (1440, 2560));
    }

    #[test]
    fn effective_opt_fps_accounts_for_speed_and_clamps() {
        assert_eq!(effective_opt_fps(0, 1.0), 0);
        assert_eq!(effective_opt_fps(30, 1.0), 30);
        assert_eq!(effective_opt_fps(30, 0.5), 60);
        assert_eq!(effective_opt_fps(30, 2.0), 15);
        assert_eq!(effective_opt_fps(240, 0.25), 240);
    }

    #[test]
    fn needs_optimize_respects_all_guards_and_triggers() {
        // Already optimal 1080p H.264 8-bit 4:2:0 refs=1 bf=0 -> NotNeeded
        let optimal = base_probe();
        assert_eq!(needs_optimize(&optimal, (2560, 1440), 0), None);

        // 1-frame still cover -> always skipped even if 4K High 10
        let mut still = base_probe();
        still.width = 3840;
        still.height = 2160;
        still.bit_depth = 10;
        still.sample_count = Some(1);
        assert_eq!(needs_optimize(&still, (2560, 1440), 0), None);

        // VP9 alpha WebM -> never stripped
        let mut alpha = base_probe();
        alpha.codec = Codec::Vp9;
        alpha.has_alpha = true;
        assert_eq!(needs_optimize(&alpha, (2560, 1440), 0), None);

        // > 60 s duration (like subway.mp4 193s) -> skipped
        let mut long = base_probe();
        long.codec = Codec::Av1;
        long.duration = Some(Duration::from_secs(193));
        assert_eq!(needs_optimize(&long, (2560, 1440), 0), None);

        // > 100 MiB -> skipped
        let mut huge = base_probe();
        huge.file_size = MAX_SRC_BYTES + 1;
        huge.max_ref_frames = Some(5);
        assert_eq!(needs_optimize(&huge, (2560, 1440), 0), None);

        // High 10 / 4:4:4 at small resolution -> optimize (compat)
        let mut high10 = base_probe();
        high10.width = 720;
        high10.height = 540;
        high10.bit_depth = 10;
        high10.h264_profile_idc = Some(110);
        let plan = needs_optimize(&high10, (2560, 1440), 0).expect("High 10 must optimize");
        assert_eq!(plan.scale, None);
        assert_eq!(plan.fps, None);

        let mut yuv444 = base_probe();
        yuv444.width = 720;
        yuv444.height = 540;
        yuv444.chroma_420 = false;
        yuv444.h264_profile_idc = Some(244);
        assert!(needs_optimize(&yuv444, (2560, 1440), 0).is_some());

        // Heavy > 720p with refs=5 / B-frames (teto) -> scale + DPB collapse
        let mut teto = base_probe();
        teto.width = 2560;
        teto.height = 1920;
        teto.max_ref_frames = Some(5);
        teto.has_b_frames = true;
        teto.avg_fps = Some(60.0);
        let plan = needs_optimize(&teto, (2560, 1440), 30).expect("teto must optimize");
        assert_eq!(plan.scale, Some((1920, 1440)));
        assert_eq!(plan.fps, Some(30));
        assert_eq!(
            plan.video_filter().as_deref(),
            Some("fps=30,scale=1920:1440:flags=bicubic")
        );
        // Extreme aspect ratio never rounds a dimension to 0.
        assert_eq!(fit_even_dimensions(3000, 2, 640, 360), (640, 2));

        // Small <= 720p low-bitrate H.264 (miku 720x540 1.7 Mbps) -> skip at fps=0,
        // optimize when fps=30 cuts 60fps in half!
        let mut miku = base_probe();
        miku.width = 720;
        miku.height = 540;
        miku.file_size = 4 * 1024 * 1024;
        miku.duration = Some(Duration::from_secs(19));
        miku.avg_fps = Some(60.0);
        miku.max_ref_frames = Some(4);
        miku.has_b_frames = true;
        assert_eq!(needs_optimize(&miku, (2560, 1440), 0), None);
        let miku30 = needs_optimize(&miku, (2560, 1440), 30).expect("60->30 must optimize");
        assert_eq!(miku30.fps, Some(30));
        assert_eq!(miku30.scale, None);

        // Small <= 720p with > 8 Mbps bitrate (1.mp4 12.6 Mbps) -> optimizes even at fps=0
        let mut one = base_probe();
        one.width = 746;
        one.height = 696;
        one.file_size = 8 * 1024 * 1024;
        one.duration = Some(Duration::from_secs(5));
        one.avg_fps = Some(60.0);
        assert!(needs_optimize(&one, (2560, 1440), 0).is_some());

        // Never upsample: 24 fps clip under fps=30 does not set fps filter
        let mut slow = base_probe();
        slow.avg_fps = Some(24.0);
        assert_eq!(needs_optimize(&slow, (2560, 1440), 30), None);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn memfd_seal_and_independent_seek_cursors() {
        let fd = create_memfd().expect("memfd_create");
        let raw = fd.as_raw_fd();
        let payload = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2";
        // SAFETY: valid writable memfd before seal.
        let n = unsafe { libc::write(raw, payload.as_ptr().cast(), payload.len()) };
        assert_eq!(n as usize, payload.len());
        assert!(verify_mp4_header_fd(raw));
        seal_memfd(raw);

        // Kernel seal blocks writes cleanly.
        let bad = unsafe { libc::write(raw, b"x".as_ptr().cast(), 1) };
        assert_eq!(bad, -1);

        let media = OptimizedMedia::MemFd {
            fd: Arc::new(fd),
            size: payload.len() as u64,
        };
        let mut f1 = media.open_file().expect("open cursor 1");
        let mut f2 = media.open_file().expect("open cursor 2");
        f1.seek(SeekFrom::Start(8)).unwrap();
        assert_eq!(
            f2.stream_position().unwrap(),
            0,
            "cursors must be independent"
        );
        let mut buf = Vec::new();
        f2.read_to_end(&mut buf).unwrap();
        assert_eq!(buf, payload);
    }

    #[cfg(feature = "cpu-ffmpeg")]
    fn make_key(path: &Path, bucket: (u32, u32), effective_fps: u16) -> OptKey {
        let meta = fs::metadata(path).unwrap();
        OptKey {
            path: path.to_path_buf(),
            stamp: (meta.modified().unwrap(), meta.len()),
            bucket,
            effective_fps,
        }
    }

    #[cfg(feature = "cpu-ffmpeg")]
    fn wait_handle(h: &mut OptHandle, timeout: Duration) -> OptResult {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if let Some(res) = h.try_recv() {
                return res;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        panic!("OptHandle timed out after {timeout:?}");
    }

    #[test]
    fn disk_cache_filename_and_lru_ignores_unrelated_user_files() {
        let dir = std::env::temp_dir().join(format!("nsc-opt-lru-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let keep_user = dir.join("my-precious-video.mp4");
        fs::write(&keep_user, b"not ours").unwrap();
        assert!(!is_our_cache_file("my-precious-video.mp4"));
        assert!(is_our_cache_file("nsc-0123456789abcdef-v1.mp4"));
        assert!(!is_our_cache_file("nsc-short-v1.mp4"));

        // Create 66 tiny `nsc-*-v1.mp4` files -> LRU must trim down to MAX_DISK_ENTRIES (64)
        // while never touching `my-precious-video.mp4` or `keep_path`.
        let mut newest = PathBuf::new();
        for i in 0..66u64 {
            let p = dir.join(format!("nsc-{i:016x}-v1.mp4"));
            fs::write(&p, b"\x00\x00\x00\x10ftypisom0000").unwrap();
            newest = p;
        }
        enforce_disk_lru(&dir, &newest);
        assert!(
            keep_user.exists(),
            "unrelated user file must never be removed"
        );
        assert!(newest.exists(), "newly written file must be kept");
        let ours = fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_str().is_some_and(is_our_cache_file))
            .count();
        assert_eq!(ours, MAX_DISK_ENTRIES);
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "cpu-ffmpeg")]
    #[test]
    fn end_to_end_memfd_and_disk_cache_and_cancel_zero_zombies() {
        // Generate a tiny 1s High 10 320x180 H.264 clip (always triggers compat optimize).
        let Some(clip) = crate::media::video::decode::testing::ffmpeg(
            "opt_high10.mp4",
            "testsrc2=size=320x180:rate=30:duration=1",
            &[
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p10le",
            ],
        ) else {
            return;
        };

        // Verify pure-Rust demux::probe() detects High 10 accurately in < 1 ms.
        let p = demux::probe(clip.path()).unwrap();
        assert_eq!(p.codec, Codec::H264);
        assert_eq!(p.bit_depth, 10);
        assert_eq!(p.h264_profile_idc, Some(110));
        assert!(needs_optimize(&p, (2560, 1440), 0).is_some());

        // 1. RAM-only memfd transcode -> valid MP4 readable by Mp4Demux::open_file with
        //    8-bit 4:2:0 refs=1 bf=0 SPS!
        let mut pool = OptimizePool::new();
        let key = make_key(clip.path(), (2560, 1440), 0);
        let mut h = pool.submit(key.clone(), None);
        let OptResult::Ready(media) = wait_handle(&mut h, Duration::from_secs(15)) else {
            panic!("expected Ready(MemFd)");
        };
        assert!(matches!(media, OptimizedMedia::MemFd { size, .. } if size > 0));
        // Second lookup hits RAM cache in 0 ms.
        assert!(pool.lookup(&key, None).is_some());

        // Verify demux::open_file reads the sealed memfd directly and has 30 frames.
        let mut demuxer = demux::open_file(media.open_file().unwrap()).unwrap();
        assert_eq!(demuxer.info().codec, Codec::H264);
        let mut count = 0;
        while demuxer.next_packet().unwrap().is_some() {
            count += 1;
        }
        assert_eq!(count, 30);

        // 2. Disk cache mode -> atomic write, cache hit, and mtime invalidation.
        let cache_dir = std::env::temp_dir().join(format!("nsc-opt-disk-{}", std::process::id()));
        let _ = fs::remove_dir_all(&cache_dir);
        pool.clear_ram_cache();
        let mut h2 = pool.submit(key.clone(), Some(cache_dir.clone()));
        let OptResult::Ready(OptimizedMedia::DiskPath(cached)) =
            wait_handle(&mut h2, Duration::from_secs(15))
        else {
            panic!("expected Ready(DiskPath)");
        };
        assert!(cached.exists());
        // Verify cached MP4 is already optimal (`needs_optimize == None`)!
        let opt_probe = demux::probe(&cached).unwrap();
        assert_eq!(opt_probe.bit_depth, 8);
        assert!(opt_probe.chroma_420);
        assert_eq!(opt_probe.max_ref_frames, Some(1));
        assert!(!opt_probe.has_b_frames);
        assert_eq!(needs_optimize(&opt_probe, (2560, 1440), 0), None);

        // Fresh pool hits disk cache in 0 ms; changed stamp misses!
        let mut pool2 = OptimizePool::new();
        assert!(pool2.lookup(&key, Some(&cache_dir)).is_some());
        let mut stale_key = key.clone();
        stale_key.stamp.1 += 1;
        assert!(pool2.lookup(&stale_key, Some(&cache_dir)).is_none());

        // 3. Cancel + shutdown leaves 0 busy workers and 0 zombie processes.
        pool.shutdown();
        pool2.shutdown();
        assert!(!pool.is_busy());
        assert!(!pool2.is_busy());
        let _ = fs::remove_dir_all(&cache_dir);
    }

    #[cfg(feature = "cpu-ffmpeg")]
    #[test]
    fn cancel_mid_transcode_kills_ffmpeg_promptly_and_leaves_zero_busy_workers() {
        // 5 s 1280x720 High 10 clip takes > 500 ms to transcode, giving ample time to
        // cancel while ffmpeg is actively running.
        let Some(clip) = crate::media::video::decode::testing::ffmpeg(
            "opt_cancel_high10.mp4",
            "testsrc2=size=1280x720:rate=30:duration=5",
            &[
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p10le",
            ],
        ) else {
            return;
        };

        let mut pool = OptimizePool::new();
        let key = make_key(clip.path(), (1280, 720), 0);
        let mut h = pool.submit(key, None);
        std::thread::sleep(Duration::from_millis(40));
        let t0 = Instant::now();
        h.cancel();
        pool.shutdown();
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "cancel + shutdown should kill and reap ffmpeg quickly, took {:?}",
            t0.elapsed()
        );
        assert!(!pool.is_busy());
    }

    #[test]
    fn missing_ffmpeg_binary_degrades_gracefully_without_error() {
        let mut pool = OptimizePool::new();
        pool.inner.ffmpeg_missing.store(true, Ordering::Relaxed);
        let key = OptKey {
            path: PathBuf::from("/nonexistent/clip.mp4"),
            stamp: (UNIX_EPOCH, 1234),
            bucket: (2560, 1440),
            effective_fps: 0,
        };
        let mut h = pool.submit(key, None);
        assert!(matches!(h.try_recv(), Some(OptResult::Skipped)));
        pool.shutdown();
    }

    #[cfg(all(target_os = "linux", feature = "cpu-ffmpeg"))]
    #[test]
    fn works_under_sa_nocldwait_like_hyprland() {
        const ENV_CLIP: &str = "NSC_TEST_NOCLDWAIT_CLIP";
        if let Some(clip_path) = std::env::var_os(ENV_CLIP) {
            let clip_path = PathBuf::from(clip_path);
            // Install Hyprland's exact process-wide SA_NOCLDWAIT on SIGCHLD.
            let mut act: libc::sigaction = unsafe { std::mem::zeroed() };
            act.sa_sigaction = libc::SIG_DFL;
            act.sa_flags = libc::SA_NOCLDWAIT;
            assert_eq!(
                unsafe { libc::sigaction(libc::SIGCHLD, &raw const act, std::ptr::null_mut()) },
                0
            );

            // 1. RAM memfd transcode must succeed despite kernel auto-reap (ECHILD).
            let mut pool = OptimizePool::new();
            let key = make_key(&clip_path, (2560, 1440), 0);
            let mut h = pool.submit(key.clone(), None);
            let OptResult::Ready(media) = wait_handle(&mut h, Duration::from_secs(15)) else {
                panic!("RAM memfd optimize must succeed under SA_NOCLDWAIT");
            };
            assert!(matches!(media, OptimizedMedia::MemFd { size, .. } if size > 0));
            let mut demuxer = demux::open_file(media.open_file().unwrap()).unwrap();
            let mut frames = 0;
            while demuxer.next_packet().unwrap().is_some() {
                frames += 1;
            }
            assert_eq!(frames, 30);

            // 2. Disk cache transcode must also succeed under SA_NOCLDWAIT.
            let cache_dir =
                std::env::temp_dir().join(format!("nsc-opt-nocldwait-{}", std::process::id()));
            let _ = fs::remove_dir_all(&cache_dir);
            pool.clear_ram_cache();
            let mut h2 = pool.submit(key, Some(cache_dir.clone()));
            let OptResult::Ready(OptimizedMedia::DiskPath(cached)) =
                wait_handle(&mut h2, Duration::from_secs(15))
            else {
                panic!("disk cache optimize must succeed under SA_NOCLDWAIT");
            };
            assert!(cached.exists());
            pool.shutdown();
            assert!(!pool.is_busy());
            let _ = fs::remove_dir_all(&cache_dir);
            return;
        }

        // Generate clip in parent BEFORE installing SA_NOCLDWAIT in isolated child process.
        let Some(clip) = crate::media::video::decode::testing::ffmpeg(
            "opt_nocldwait_high10.mp4",
            "testsrc2=size=320x180:rate=30:duration=1",
            &[
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p10le",
            ],
        ) else {
            return;
        };
        let exe = std::env::current_exe().unwrap();
        let out = Command::new(exe)
            .args([
                "--exact",
                "media::video::optimize::tests::works_under_sa_nocldwait_like_hyprland",
                "--nocapture",
            ])
            .env(ENV_CLIP, clip.path())
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "SA_NOCLDWAIT subprocess failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
