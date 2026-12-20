//! Video: decoding runs on its own thread; only the latest ready frame is exposed.
//!
//! The thread sleeps while nobody requests frames (no active screen capture),
//! with a 1200 ms inactivity threshold (capture stop and off-workspace soft-idle
//! sleep immediately via `Source::idle`). After waking, the clock restarts from
//! the current frame instead of catching up on missed time.
//! A source opened ahead of its first capture stops at its first frame until it
//! is shown, so the video starts from its beginning there.
//! Dropping the source stops and joins the thread, so nothing is left
//! running after the plugin is unloaded.

pub mod backend;
pub mod bitstream;
pub mod decode;
pub mod demux;
pub mod optimize;
pub mod pipeline;
pub mod yuv;

use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use super::{Kind, MediaError, Source};
use crate::config::Settings;
use crate::frame::{CpuFormat, CpuFrame, Frame, FrameData};
use pipeline::{DecodedFrame, Next, Pipeline, ReadyFrame, Step};

/// How long frames can go unrequested before the thread goes to sleep.
const IDLE_AFTER: Duration = Duration::from_millis(1200);
/// A frame later than this is dropped instead of shown.
const DROP_LATE: Duration = Duration::from_millis(80);
/// How many late frames are dropped one after another before playback gives up catching up.
const LATE_IN_A_ROW: u32 = 3;
/// Pacing slack added to future `next_due` intervals so the compositor pump wakes just
/// *after* the worker publishes instead of sub-millisecond early.
const PACE_SLACK: Duration = Duration::from_micros(300);
/// Backoff schedule (ms) when `next_due` is absent or already passed, eliminating 500 Hz
/// timer spin during slow decodes; resets to 0 on every frame publish or future `next_due`.
const SOON_STEPS_MS: [u64; 3] = [4, 8, 16];
/// Lead time before presentation when pace-before-convert triggers GPU output conversion.
const PACE_LEAD: Duration = Duration::from_millis(3);
/// Upper bound returned by `next_frame_in` while a multi-frame video is active so the
/// shim's pump checks in before `IDLE_AFTER` (1200 ms) at ~1 Hz.
const KEEPALIVE_MAX: Duration = Duration::from_millis(900);

#[derive(Default)]
struct Shared {
    latest: Option<Frame>,
    generation: u64,
    watched: Option<Instant>,
    /// When the cover first reached the screen (see `Source::shown`).
    shown: Option<Instant>,
    quit: bool,
    /// Fatal thread error (shown to the user). The thread is gone, the video stopped there.
    error: Option<String>,
    ended: bool,
    /// Looped 1-frame video frozen on frame 0 (0% CPU/GPU until target/format changes).
    frozen: bool,
    /// The size the frames are drawn at (0 = unknown), see `Decoder::set_target`.
    target: (u32, u32),
    /// Frames in video memory can't be shown, see `Decoder::refuse_video_memory`.
    pixels_only: bool,
    /// CPU NV12 frames can't be shown, see `Decoder::refuse_cpu_nv12`.
    cpu_nv12_refused: bool,
    /// Forces the next decoded frame to be published even if pixels match the previous
    /// CPU frame (set on format refusals so a rejected frame is never skipped).
    needs_republish: bool,
    /// Consecutive `next_frame_in` misses (`due <= now` or unknown), indexing `SOON_STEPS_MS`.
    miss_streak: u8,
    /// When the next frame is expected: the time of the one that is waiting for it, or a
    /// guess from the gap between frames while it is still being decoded.
    next_due: Option<Instant>,
    /// DMA-BUF `buffer_id`s whose GPU backing was destroyed/trimmed and must be evicted
    /// from the compositor shim's EGLImage cache.
    evicted: Vec<u64>,
}

struct Sync {
    state: Mutex<Shared>,
    cv: Condvar,
    cancel: AtomicBool,
}

impl Sync {
    fn lock(&self) -> MutexGuard<'_, Shared> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

pub struct VideoSource {
    sync: Arc<Sync>,
    worker: Option<JoinHandle<()>>,
    sent: u64,
    /// Ensures `next_frame_in` wakes a static screen at most once on a permanent decode
    /// error (`st.error.is_some()`), then returns `None` forever (zero 42 Hz spin).
    error_notified: bool,
    path: String,
}

impl VideoSource {
    pub fn open(
        path: &Path,
        speed: f64,
        looped: bool,
        settings: &Settings,
        max_fps: u16,
    ) -> Result<Self, MediaError> {
        let shown = path.display().to_string();
        let pipeline =
            backend::open_pipeline(path, looped, settings).map_err(|reason| MediaError::Video {
                path: shown.clone(),
                reason,
            })?;
        Self::spawn(pipeline, speed, max_fps, shown)
    }

    /// Opens a video source directly from an already-open seekable `File` (such as a
    /// sealed anonymous RAM `memfd`), keeping `display_path` for user-facing errors.
    pub fn open_file(
        file: File,
        display_path: &Path,
        speed: f64,
        looped: bool,
        settings: &Settings,
        max_fps: u16,
    ) -> Result<Self, MediaError> {
        let shown = display_path.display().to_string();
        let pipeline = backend::open_pipeline_file(file, looped, settings).map_err(|reason| {
            MediaError::Video {
                path: shown.clone(),
                reason,
            }
        })?;
        Self::spawn(pipeline, speed, max_fps, shown)
    }

    fn spawn(
        mut pipeline: Pipeline,
        speed: f64,
        max_fps: u16,
        path: String,
    ) -> Result<Self, MediaError> {
        let sync = Arc::new(Sync {
            state: Mutex::new(Shared::default()),
            cv: Condvar::new(),
            cancel: AtomicBool::new(false),
        });
        let s2 = Arc::clone(&sync);
        let speed = crate::config::sanitize_speed(speed);
        pipeline.set_fps_cap(max_fps, speed);
        let worker = std::thread::Builder::new()
            .name("noshare-video".into())
            .spawn(move || {
                // a panic in the decoder must not take down the compositor
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    run(pipeline, speed, max_fps, &s2)
                }));
                if r.is_err() {
                    let mut st = s2.lock();
                    st.error.get_or_insert_with(|| "decoder crashed".into());
                    s2.cv.notify_all();
                }
            })
            .map_err(|e| MediaError::Video {
                path: path.clone(),
                reason: format!("spawn video thread: {e}"),
            })?;
        Ok(Self {
            sync,
            worker: Some(worker),
            sent: 0,
            error_notified: false,
            path,
        })
    }
}

impl Source for VideoSource {
    fn kind(&self) -> Kind {
        Kind::Video
    }

    fn poll(&mut self, now: Instant) -> Result<Option<Frame>, MediaError> {
        let mut st = self.sync.lock();
        // also after frames were shown: the picture would stand still for good, unexplained
        if let Some(e) = &st.error {
            self.error_notified = true;
            return Err(MediaError::Video {
                path: self.path.clone(),
                reason: e.clone(),
            });
        }
        self.watch(&mut st, now);
        if st.generation == self.sent {
            return Ok(None);
        }
        self.sent = st.generation;
        Ok(st.latest.take())
    }

    fn wait_first_frame(
        &mut self,
        deadline: Instant,
        cancel: &AtomicBool,
    ) -> Result<Option<Frame>, MediaError> {
        let mut st = self.sync.lock();
        loop {
            if let Some(e) = &st.error {
                self.error_notified = true;
                return Err(MediaError::Video {
                    path: self.path.clone(),
                    reason: e.clone(),
                });
            }
            if st.generation != self.sent {
                self.watch(&mut st, Instant::now());
                self.sent = st.generation;
                return Ok(st.latest.take());
            }
            if st.ended || st.quit || cancel.load(Ordering::Relaxed) {
                return Ok(None);
            }
            let now = Instant::now();
            self.watch(&mut st, now);
            if now >= deadline {
                return Ok(None);
            }
            let wait = deadline
                .saturating_duration_since(now)
                .min(Duration::from_millis(20));
            st = self
                .sync
                .cv
                .wait_timeout(st, wait)
                .map(|(g, _)| g)
                .unwrap_or_else(|e| e.into_inner().0);
        }
    }

    /// Until now the thread has stopped at the first frame, the one the loader took (see
    /// `wanted`): the video goes on from there.
    fn shown(&mut self) {
        let mut st = self.sync.lock();
        if st.shown.is_none() {
            st.shown = Some(Instant::now());
            self.sync.cv.notify_all();
        }
    }

    fn set_target(&mut self, width: u32, height: u32) {
        let mut st = self.sync.lock();
        if st.target != (width, height) {
            st.target = (width, height);
            if st.frozen {
                st.frozen = false;
                st.watched = Some(Instant::now());
            }
            self.sync.cv.notify_all();
        }
    }

    fn refuse_video_memory(&mut self) {
        let mut st = self.sync.lock();
        st.pixels_only = true;
        st.needs_republish = true;
        if st.frozen {
            st.frozen = false;
            st.watched = Some(Instant::now());
        }
        // the frame that is waiting came the same way
        if st
            .latest
            .as_ref()
            .is_some_and(|f| !matches!(f.data, FrameData::Cpu(_)))
        {
            st.latest = None;
        }
        self.sync.cv.notify_all();
    }

    fn refuse_cpu_nv12(&mut self) {
        let mut st = self.sync.lock();
        st.cpu_nv12_refused = true;
        st.needs_republish = true;
        if st.frozen {
            st.frozen = false;
            st.watched = Some(Instant::now());
        }
        if st.latest.as_ref().is_some_and(|f| is_cpu_nv12(&f.data)) {
            st.latest = None;
        }
        self.sync.cv.notify_all();
    }

    fn take_evicted_buffers(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.sync.lock().evicted)
    }

    fn idle(&mut self, _soft: bool) {
        let mut st = self.sync.lock();
        // Clearing `watched` drops `wanted(&st)` immediately so the worker runs
        // `pipe.idle()` and releases GPU buffers without waiting for `IDLE_AFTER`.
        st.watched = None;
        self.sync.cv.notify_all();
    }

    fn next_frame_in(&mut self, now: Instant) -> Option<Duration> {
        let mut st = self.sync.lock();
        // Permanent decode failure: wake a static screen at most once so `poll()` can
        // surface the error, then return `None` forever (eliminates 42 Hz pump spin).
        if st.error.is_some() {
            return if self.error_notified {
                None
            } else {
                self.error_notified = true;
                Some(Duration::ZERO)
            };
        }
        if st.generation != self.sent && st.latest.is_some() {
            self.watch(&mut st, now);
            st.miss_streak = 0;
            return Some(Duration::ZERO);
        }
        if st.ended || st.frozen {
            return None;
        }
        self.watch(&mut st, now);
        Some(match st.next_due {
            Some(due) if due > now => {
                st.miss_streak = 0;
                due.saturating_duration_since(now)
                    .saturating_add(PACE_SLACK)
                    .min(KEEPALIVE_MAX)
            }
            _ => {
                let idx = usize::from(st.miss_streak).min(SOON_STEPS_MS.len() - 1);
                st.miss_streak = st.miss_streak.saturating_add(1);
                Duration::from_millis(SOON_STEPS_MS[idx])
            }
        })
    }
}

impl VideoSource {
    /// Somebody wants frames: wake the thread if it went to sleep.
    fn watch(&self, st: &mut Shared, now: Instant) {
        let asleep = !wanted(st);
        st.watched = Some(now);
        if asleep && !st.frozen {
            self.sync.cv.notify_all();
        }
    }
}

impl Drop for VideoSource {
    fn drop(&mut self) {
        self.sync.cancel.store(true, Ordering::Relaxed);
        {
            let mut st = self.sync.lock();
            st.quit = true;
        }
        self.sync.cv.notify_all();
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

fn is_cpu_nv12(data: &FrameData) -> bool {
    matches!(
        data,
        FrameData::Cpu(c) if matches!(c.format, CpuFormat::Nv12 { .. })
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct CpuMeta {
    width: u32,
    height: u32,
    stride: u32,
    format: CpuFormat,
}

impl CpuMeta {
    fn of(f: &CpuFrame) -> Self {
        Self {
            width: f.width,
            height: f.height,
            stride: f.stride,
            format: f.format,
        }
    }
}

fn cpu_weak(data: &FrameData) -> Option<(CpuMeta, Weak<[u8]>)> {
    match data {
        FrameData::Cpu(c) => Some((CpuMeta::of(c), Arc::downgrade(&c.pixels))),
        #[cfg(target_os = "linux")]
        FrameData::DmaBuf(_) => None,
    }
}

/// Two-stage exact CPU frame equality check:
/// 1. 64 strided 8-byte probes across the buffer (~50 ns reject on changing frames).
/// 2. Exact byte-slice compare only when all 64 probes match.
fn cpu_pixels_equal(prev: &[u8], cur: &[u8]) -> bool {
    if prev.len() != cur.len() {
        return false;
    }
    let len = prev.len();
    if len >= 64 * 8 {
        let max_off = len - 8;
        let step = max_off / 63;
        for i in 0..64 {
            let off = if i == 63 { max_off } else { i * step };
            if prev[off..off + 8] != cur[off..off + 8] {
                return false;
            }
        }
    }
    prev == cur
}

/// Checks whether `data` is byte-identical to the last published CPU frame without
/// keeping a strong `Arc<[u8]>` reference alive across decodes (zero extra RAM / pool pins).
fn is_duplicate_cpu_frame(last_cpu: Option<&(CpuMeta, Weak<[u8]>)>, data: &FrameData) -> bool {
    let FrameData::Cpu(cur) = data else {
        return false;
    };
    let Some((prev_meta, prev_weak)) = last_cpu else {
        return false;
    };
    if *prev_meta != CpuMeta::of(cur) {
        return false;
    }
    let Some(prev) = prev_weak.upgrade() else {
        return false;
    };
    Arc::ptr_eq(&prev, &cur.pixels) || cpu_pixels_equal(&prev, &cur.pixels)
}

fn wait_slice(st: &Shared, left: Duration) -> Duration {
    let idle_left = st
        .watched
        .map_or(Duration::ZERO, |t| IDLE_AFTER.saturating_sub(t.elapsed()));
    left.min(idle_left.max(Duration::from_millis(1)))
}

fn flush_evicted(pipe: &mut Pipeline, sync: &Sync) {
    let ids = pipe.take_evicted_buffers();
    if !ids.is_empty() {
        sync.lock().evicted.extend(ids);
    }
}

fn is_watched(st: &Shared) -> bool {
    st.watched.is_some_and(|t| t.elapsed() < IDLE_AFTER)
}

/// The thread has something to do: somebody watches, and the video is on screen, or
/// its first frame isn't there yet. The loader takes the first frame of a cover opened
/// ahead of its first capture, possibly long before: the video must not play on unseen
/// until then, a short one that doesn't loop would be over.
fn wanted(st: &Shared) -> bool {
    is_watched(st) && (st.shown.is_some() || st.generation == 0)
}

/// `d` of the video's time in wall time at `speed`, or as much as a `Duration` holds.
fn scaled(d: Duration, speed: f64) -> Duration {
    Duration::try_from_secs_f64(d.as_secs_f64() / speed).unwrap_or(Duration::MAX)
}

/// `d` after `t`. Timestamps come from the file: one further off than a century is due no
/// sooner than in a century, instead of past what an `Instant` holds.
fn later(t: Instant, d: Duration) -> Instant {
    const CENTURY: Duration = Duration::from_secs(100 * 365 * 24 * 60 * 60);
    t.checked_add(d.min(CENTURY)).unwrap_or(t)
}

enum WorkItem {
    Frame(DecodedFrame),
    Ready { pts: Duration },
}

fn run(mut pipe: Pipeline, speed: f64, max_fps: u16, sync: &Sync) {
    // (wall time, pts): the clock's reference point
    let mut origin: Option<(Instant, Duration)> = None;
    let mut fps_gate = crate::clock::FpsGate::new(max_fps);
    let mut target = (0, 0);
    let mut pixels_only = false;
    let mut cpu_nv12_refused = false;
    let mut last_pts: Option<Duration> = None;
    let mut late = 0u32; // frames dropped in a row
    // the frame that was waiting for its time when watching stopped: shown first after that,
    // if it is kept (see the sleep)
    let mut pending: Option<DecodedFrame> = None;
    // when the last frame was handed out, and its pts
    let mut handed: Option<(Instant, Duration)> = None;
    // the cover has been on screen (see `wanted`)
    let mut on_screen = false;
    // whether the most recently published frame used video memory (DMA-BUF)
    let mut last_was_dmabuf = false;
    // weak reference to the last published CPU frame's buffer for zero-RAM duplicate skipping
    let mut last_cpu: Option<(CpuMeta, Weak<[u8]>)> = None;

    loop {
        // nobody is watching: give back what is only kept between frames (outside the
        // lock: the render thread takes it for every poll), then sleep
        let (idle, dropped) = {
            let mut st = sync.lock();
            let idle = !st.quit && !wanted(&st);
            let dropped = if idle
                && !is_watched(&st)
                && st.shown.is_some()
                && pipe.looped()
                && st
                    .latest
                    .as_ref()
                    .is_some_and(|f| !matches!(f.data, FrameData::Cpu(_)))
            {
                st.latest.take()
            } else {
                None
            };
            (idle, dropped)
        };
        drop(dropped);
        if idle {
            // A frame that was waiting for its time in video memory holds one of the
            // decoder's buffers for as long as this sleeps, possibly for good: let it go
            // first, so it is given back too. The clock starts over after the sleep anyway,
            // a looped video goes on from the frame after it. One that doesn't loop keeps
            // it: it may be the last one, which stays up when the video has ended.
            if pipe.looped() {
                pending = pending.filter(|f| matches!(f.data, FrameData::Cpu(_)));
            }
            pipe.idle();
            flush_evicted(&mut pipe, sync);
        }
        let (size, refused, nv12_refused) = {
            let mut st = sync.lock();
            let mut slept = false;
            while !st.quit && !wanted(&st) {
                slept = true;
                // Sleep until watch()/shown()/drop() notifies us; zero wakeups while idle.
                st = sync.cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            if st.quit {
                drop(st);
                flush_evicted(&mut pipe, sync);
                return;
            }
            if let (false, Some(at)) = (on_screen, st.shown) {
                on_screen = true;
                // the first frame is on screen since it was shown (or since it came, if that
                // was later): the clock starts there, the next frame is a frame's time away
                origin = handed.map(|(t, pts)| (t.max(at), pts));
            } else if slept {
                origin = None; // after sleeping, resume from the current position instead of catching up
                fps_gate.reset();
            }
            (st.target, st.pixels_only, st.cpu_nv12_refused)
        };
        // told to the decoder outside the lock, like everything that can take a moment
        if size != target {
            target = size;
            pipe.set_target(target.0, target.1);
        }
        if refused && !pixels_only {
            pixels_only = true;
            last_cpu = None;
            pipe.refuse_video_memory();
            pending = pending.filter(|f| matches!(f.data, FrameData::Cpu(_)));
            flush_evicted(&mut pipe, sync);
        }
        if nv12_refused && !cpu_nv12_refused {
            cpu_nv12_refused = true;
            last_cpu = None;
            pipe.refuse_cpu_nv12();
            pending = pending.filter(|f| !is_cpu_nv12(&f.data));
        }

        let (item, from_pending) = match pending.take() {
            Some(f) => (WorkItem::Frame(f), true),
            None => {
                let step = pipe.next_step_cancellable(&sync.cancel);
                flush_evicted(&mut pipe, sync);
                match step {
                    Ok(Step::Frame(f)) => (WorkItem::Frame(f), false),
                    Ok(Step::Ready { pts }) => (WorkItem::Ready { pts }, false),
                    Ok(Step::Cancelled) => return,
                    Ok(Step::Frozen { .. }) => {
                        // A looped 1-frame video finished pass 1: snapshot a GPU frame
                        // to CPU memory so GPU rings/surfaces release, idle the decoder,
                        // and park at 0% CPU/GPU until target size or output format changes.
                        if last_was_dmabuf
                            && !sync.cancel.load(Ordering::Relaxed)
                            && pipe.restart_for_cpu().is_ok()
                            && let Ok(Next::Frame(cpu_f)) =
                                pipe.next_frame_cancellable(&sync.cancel)
                            && matches!(cpu_f.data, FrameData::Cpu(_))
                        {
                            pixels_only = true;
                            last_was_dmabuf = false;
                            last_cpu = cpu_weak(&cpu_f.data);
                            let mut st = sync.lock();
                            if !st.quit {
                                st.generation += 1;
                                let generation = st.generation;
                                st.latest = Some(Frame {
                                    generation,
                                    data: cpu_f.data,
                                });
                                st.needs_republish = false;
                                st.miss_streak = 0;
                            }
                            drop(st);
                            sync.cv.notify_all();
                        }
                        pipe.idle();
                        flush_evicted(&mut pipe, sync);
                        let (new_size, new_refused, new_nv12_refused) = {
                            let mut st = sync.lock();
                            st.frozen = true;
                            st.next_due = None;
                            st.miss_streak = 0;
                            while !st.quit
                                && st.target == target
                                && !(st.pixels_only && !pixels_only)
                                && !(st.cpu_nv12_refused && !cpu_nv12_refused)
                                && !st.needs_republish
                            {
                                st = sync.cv.wait(st).unwrap_or_else(|e| e.into_inner());
                            }
                            st.frozen = false;
                            if st.quit {
                                drop(st);
                                flush_evicted(&mut pipe, sync);
                                return;
                            }
                            (st.target, st.pixels_only, st.cpu_nv12_refused)
                        };
                        if new_size != target {
                            target = new_size;
                            pipe.set_target(target.0, target.1);
                        }
                        if new_refused && !pixels_only {
                            pixels_only = true;
                            last_cpu = None;
                            pipe.refuse_video_memory();
                            flush_evicted(&mut pipe, sync);
                        }
                        if new_nv12_refused && !cpu_nv12_refused {
                            cpu_nv12_refused = true;
                            last_cpu = None;
                            pipe.refuse_cpu_nv12();
                        }
                        if let Err(e) = pipe.unfreeze_single_frame() {
                            flush_evicted(&mut pipe, sync);
                            drop(pipe);
                            let mut st = sync.lock();
                            st.error = Some(e);
                            sync.cv.notify_all();
                            return;
                        }
                        origin = None;
                        last_pts = None;
                        fps_gate.reset();
                        continue;
                    }
                    Ok(Step::End) => {
                        // On a 1-frame non-looped GPU cover, snapshot the picture into CPU
                        // memory before dropping `pipe` so VkDevice frees to 0 MiB VRAM with
                        // zero pinned GPU BOs and survives late `refuse_video_memory()`.
                        if last_was_dmabuf
                            && pipe.frames_emitted() == 1
                            && !sync.cancel.load(Ordering::Relaxed)
                            && pipe.restart_for_cpu().is_ok()
                            && let Ok(Next::Frame(cpu_f)) =
                                pipe.next_frame_cancellable(&sync.cancel)
                            && matches!(cpu_f.data, FrameData::Cpu(_))
                        {
                            let mut st = sync.lock();
                            if !st.quit {
                                st.generation += 1;
                                let generation = st.generation;
                                st.latest = Some(Frame {
                                    generation,
                                    data: cpu_f.data,
                                });
                            }
                        }
                        // Trim un-pinned sibling GPU ring slots and surface their eviction IDs so
                        // the shim releases dead sibling EGLImages while keeping the final frame
                        // intact, then release decoder, demuxer, and GPU resources immediately.
                        pipe.idle();
                        flush_evicted(&mut pipe, sync);
                        drop(pipe);
                        let mut st = sync.lock();
                        st.ended = true;
                        st.next_due = None;
                        sync.cv.notify_all();
                        return;
                    }
                    Err(e) => {
                        flush_evicted(&mut pipe, sync);
                        drop(pipe);
                        let mut st = sync.lock();
                        st.error = Some(e);
                        sync.cv.notify_all();
                        return;
                    }
                }
            }
        };

        let item_pts = match &item {
            WorkItem::Frame(f) => f.pts,
            WorkItem::Ready { pts } => *pts,
        };
        // Real-time FPS gate: drop intermediate frames before GPU convert/copy or
        // non-gated decoder upload while preserving 1:1 playback speed. CPU decoders
        // (`ffmpeg`, `av1`, `vpx`, `h264`) already gate before `yuv::Converter::convert()`,
        // so skip double-gating their emitted frames here.
        if fps_gate.is_enabled()
            && (matches!(item, WorkItem::Ready { .. }) || !pipe.decoder_handles_fps_cap())
        {
            let wall_pts = scaled(item_pts, speed);
            if from_pending {
                if fps_gate.next_due().is_none() {
                    let _ = fps_gate.accept(wall_pts);
                }
            } else if !fps_gate.accept(wall_pts) {
                if matches!(item, WorkItem::Ready { .. }) {
                    let res = pipe.drop_ready();
                    flush_evicted(&mut pipe, sync);
                    if let Err(e) = res {
                        drop(pipe);
                        let mut st = sync.lock();
                        st.error = Some(e);
                        sync.cv.notify_all();
                        return;
                    }
                }
                continue;
            }
        }
        let (t0, pts0) = *origin.get_or_insert((Instant::now(), item_pts));
        let mut due = later(t0, scaled(item_pts.saturating_sub(pts0), speed));
        let now = Instant::now();
        // Late by more than a frame can be: drop it so we don't fall further behind. But
        // a decoder that is slower than the video falls behind anyway, and a dropped frame
        // costs it as much as a shown one: then nothing would ever be shown again. After a
        // few in a row, go on from this frame, slower than the video.
        if now.saturating_duration_since(due) > DROP_LATE {
            late += 1;
            if late <= LATE_IN_A_ROW {
                if matches!(item, WorkItem::Ready { .. }) {
                    // Discard the late DPB picture without GPU conversion/copy so the
                    // next packet can advance; propagate fatal/exhausted fallback errors.
                    let res = pipe.drop_ready();
                    flush_evicted(&mut pipe, sync);
                    if let Err(e) = res {
                        drop(pipe);
                        let mut st = sync.lock();
                        st.error = Some(e);
                        sync.cv.notify_all();
                        return;
                    }
                }
                last_pts = Some(item_pts);
                continue;
            }
            origin = Some((now, item_pts));
            due = now;
        }
        late = 0;

        // Pace-before-convert (Vulkan Video): sleep until `due - PACE_LEAD` while the
        // decoded picture remains in the DPB (0 output ring buffers pinned), then convert
        // right before publish. Target/refusal updates during the wait are applied and
        // pacing continues until `convert_at` arrives.
        let frame = match item {
            WorkItem::Frame(f) => f,
            WorkItem::Ready { .. } => {
                let convert_at = due.checked_sub(PACE_LEAD).unwrap_or(due);
                let mut aborted_unwatched = false;
                loop {
                    if convert_at
                        .saturating_duration_since(Instant::now())
                        .is_zero()
                    {
                        break;
                    }
                    let mut st = sync.lock();
                    st.next_due = Some(due);
                    while !st.quit
                        && wanted(&st)
                        && !(st.pixels_only && !pixels_only)
                        && !(st.cpu_nv12_refused && !cpu_nv12_refused)
                        && st.target == target
                    {
                        let left = convert_at.saturating_duration_since(Instant::now());
                        if left.is_zero() {
                            break;
                        }
                        let timeout = wait_slice(&st, left);
                        st = sync
                            .cv
                            .wait_timeout(st, timeout)
                            .map(|(g, _)| g)
                            .unwrap_or_else(|e| e.into_inner().0);
                    }
                    if st.quit {
                        drop(st);
                        flush_evicted(&mut pipe, sync);
                        return;
                    }
                    if !wanted(&st) {
                        // Picture stays in DPB unconverted; next wakeup picks it right up.
                        st.next_due = None;
                        aborted_unwatched = true;
                        break;
                    }
                    let (new_size, new_refused, new_nv12_refused) =
                        (st.target, st.pixels_only, st.cpu_nv12_refused);
                    drop(st);
                    if new_size != target {
                        target = new_size;
                        pipe.set_target(target.0, target.1);
                    }
                    if new_refused && !pixels_only {
                        pixels_only = true;
                        last_cpu = None;
                        pipe.refuse_video_memory();
                        flush_evicted(&mut pipe, sync);
                    }
                    if new_nv12_refused && !cpu_nv12_refused {
                        cpu_nv12_refused = true;
                        last_cpu = None;
                        pipe.refuse_cpu_nv12();
                    }
                }
                if aborted_unwatched {
                    continue;
                }
                // Release any stale unconsumed DMA-BUF still sitting in `st.latest`
                // before converting the next picture so its ring slot returns to the
                // GPU helper via `give_back()` first (eliminates RingFull BGRA spills).
                let stale = {
                    let mut st = sync.lock();
                    if st.shown.is_some()
                        && st
                            .latest
                            .as_ref()
                            .is_some_and(|f| !matches!(f.data, FrameData::Cpu(_)))
                    {
                        st.latest.take()
                    } else {
                        None
                    }
                };
                drop(stale);
                let converted = pipe.finish_ready();
                flush_evicted(&mut pipe, sync);
                match converted {
                    Ok(ReadyFrame::Frame(f)) => f,
                    Ok(ReadyFrame::Duplicate { pts }) => {
                        // GPU duplicate `show_existing_frame` already shown on screen:
                        // advance pacing state identically to CPU duplicate skipping so
                        // the next new frame computes a normal frame gap (no 900 ms
                        // pump freeze after a long hold).
                        let after = last_pts
                            .map(|p| scaled(pts.saturating_sub(p), speed))
                            .filter(|gap| !gap.is_zero())
                            .map(|gap| later(due, gap));
                        last_pts = Some(pts);
                        handed = Some((Instant::now(), pts));
                        let mut st = sync.lock();
                        if st.quit {
                            drop(st);
                            flush_evicted(&mut pipe, sync);
                            return;
                        }
                        st.next_due = after;
                        st.miss_streak = 0;
                        continue;
                    }
                    Ok(ReadyFrame::Empty) => {
                        if last_pts.is_none() {
                            origin = None;
                            fps_gate.reset();
                        }
                        continue;
                    }
                    Err(e) => {
                        drop(pipe);
                        let mut st = sync.lock();
                        st.error = Some(e);
                        sync.cv.notify_all();
                        return;
                    }
                }
            }
        };

        // the frame after this one, if the gap stays the same
        let after = last_pts
            .map(|p| scaled(frame.pts.saturating_sub(p), speed))
            .filter(|gap| !gap.is_zero())
            .map(|gap| later(due, gap));

        let is_cpu = matches!(frame.data, FrameData::Cpu(_));
        let is_nv12 = is_cpu_nv12(&frame.data);
        let now = Instant::now();
        if due > now {
            // Wait until display time, waking on quit, video-memory refusal (for DMA-BUF
            // frames), or CPU-NV12 refusal (for NV12 frames). Watching stops without a
            // word (no more polls): look at it now and then, and when it has stopped,
            // sleep and give back what the decoder keeps between frames.
            let mut st = sync.lock();
            st.next_due = Some(due);
            while !st.quit
                && wanted(&st)
                && !(st.pixels_only && !is_cpu)
                && !(st.cpu_nv12_refused && is_nv12)
            {
                let left = due.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    break;
                }
                let timeout = wait_slice(&st, left);
                st = sync
                    .cv
                    .wait_timeout(st, timeout)
                    .map(|(g, _)| g)
                    .unwrap_or_else(|e| e.into_inner().0);
            }
            if st.quit {
                drop(st);
                flush_evicted(&mut pipe, sync);
                return;
            }
            if (st.pixels_only && !is_cpu) || (st.cpu_nv12_refused && is_nv12) {
                st.next_due = None;
                continue;
            }
            if !wanted(&st) {
                // asking wakes the thread, which then hands this frame out right away
                st.next_due = None;
                pending = Some(frame);
                continue;
            }
        }

        // Compare outside `sync.lock()` so Hyprland's render thread never waits on a
        // full-frame byte compare; `prev` Arc drops immediately before locking.
        let is_dup = is_duplicate_cpu_frame(last_cpu.as_ref(), &frame.data);

        let mut st = sync.lock();
        if st.quit {
            drop(st);
            flush_evicted(&mut pipe, sync);
            return;
        }
        if (st.pixels_only && !is_cpu) || (st.cpu_nv12_refused && is_nv12) {
            st.next_due = None;
            continue;
        }
        if is_dup && st.generation > 0 && !st.needs_republish {
            last_pts = Some(frame.pts);
            handed = Some((Instant::now(), frame.pts));
            st.next_due = after;
            st.miss_streak = 0;
            drop(st);
            drop(frame);
            continue;
        }
        last_was_dmabuf = !is_cpu;
        last_cpu = cpu_weak(&frame.data);
        last_pts = Some(frame.pts);
        handed = Some((Instant::now(), frame.pts));
        st.generation += 1;
        let generation = st.generation;
        st.latest = Some(Frame {
            generation,
            data: frame.data,
        });
        st.next_due = after;
        st.miss_streak = 0;
        st.needs_republish = false;
        drop(st);
        sync.cv.notify_all(); // the first poll may be waiting for this frame
    }
}

#[cfg(test)]
mod tests {
    use super::pipeline::Demuxer;
    use super::pipeline::testing::{FakeDecoder, FakeDemux, Tracks};
    use super::*;

    /// A source on screen from the start.
    fn source(frames: u32, step_ms: u64, looped: bool) -> VideoSource {
        let pipe = Pipeline::new(
            Box::new(FakeDemux::new(frames, Duration::from_millis(step_ms))),
            Box::new(FakeDecoder::default()),
            looped,
        );
        shown(pipe, "fake")
    }

    fn shown(pipe: Pipeline, name: &str) -> VideoSource {
        let mut s = VideoSource::spawn(pipe, 1.0, 0, name.into()).unwrap();
        s.shown();
        s
    }

    /// The number of the fake decoder's frame (see `InVideoMemory` for one in video memory).
    fn number(f: &Frame) -> u8 {
        match &f.data {
            FrameData::Cpu(c) => c.pixels[0],
            #[cfg(target_os = "linux")]
            FrameData::DmaBuf(d) => d.buffer as u8,
        }
    }

    fn wait_frame(s: &mut VideoSource, timeout: Duration) -> Option<Frame> {
        let end = Instant::now() + timeout;
        while Instant::now() < end {
            if let Some(f) = s.poll(Instant::now()).unwrap() {
                return Some(f);
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        None
    }

    /// Takes three times a frame's time to decode it.
    struct SlowDecoder(FakeDecoder);
    impl pipeline::Decoder for SlowDecoder {
        fn name(&self) -> &'static str {
            "slow"
        }
        fn decode(
            &mut self,
            p: &pipeline::Packet,
        ) -> pipeline::PipeResult<Vec<pipeline::DecodedFrame>> {
            std::thread::sleep(Duration::from_millis(60));
            self.0.decode(p)
        }
        fn flush(&mut self) -> pipeline::PipeResult<Vec<pipeline::DecodedFrame>> {
            self.0.flush()
        }
        fn reset(&mut self) {
            self.0.reset();
        }
    }

    #[test]
    fn a_decoder_slower_than_the_video_still_shows_frames() {
        let pipe = Pipeline::new(
            Box::new(FakeDemux::new(1000, Duration::from_millis(20))),
            Box::new(SlowDecoder(FakeDecoder::default())),
            true,
        );
        let mut s = shown(pipe, "slow");
        // It used to stop for good after the first three or four. Now it shows one of every
        // few frames it decodes, however slowly that goes on a busy machine: wait for well
        // more than four, with a deadline only for when they never come.
        const WANTED: u32 = 12;
        let end = Instant::now() + Duration::from_secs(20);
        let mut shown = 0;
        while shown < WANTED && Instant::now() < end {
            if s.poll(Instant::now()).unwrap().is_some() {
                shown += 1;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(shown, WANTED, "only {shown} frames");
    }

    #[test]
    fn produces_frames_while_watched() {
        let mut s = source(50, 10, true);
        let a = wait_frame(&mut s, Duration::from_secs(2)).expect("first frame");
        let b = wait_frame(&mut s, Duration::from_secs(2)).expect("next frame");
        assert!(b.generation > a.generation);
    }

    #[test]
    fn sleeps_when_not_watched() {
        let mut s = source(1000, 5, true);
        wait_frame(&mut s, Duration::from_secs(2)).expect("frame");
        std::thread::sleep(IDLE_AFTER + Duration::from_millis(200));
        let before = s.sync.lock().generation;
        std::thread::sleep(Duration::from_millis(300));
        let after = s.sync.lock().generation;
        assert_eq!(before, after, "no decoding without viewers");
    }

    #[test]
    fn asking_for_the_next_frame_keeps_it_awake() {
        let mut s = source(1000, 5, true);
        wait_frame(&mut s, Duration::from_secs(2)).expect("frame");
        // no poll for longer than IDLE_AFTER, only the question
        let end = Instant::now() + IDLE_AFTER + Duration::from_millis(200);
        while Instant::now() < end {
            assert!(s.next_frame_in(Instant::now()).is_some());
            std::thread::sleep(Duration::from_millis(20));
        }
        let before = s.sync.lock().generation;
        let end = Instant::now() + Duration::from_millis(300);
        while Instant::now() < end {
            s.next_frame_in(Instant::now());
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(s.sync.lock().generation > before, "still decoding");
    }

    #[test]
    fn next_frame_in_follows_the_frame_times() {
        let step = Duration::from_millis(150);
        let mut s = source(50, 150, true);
        wait_frame(&mut s, Duration::from_secs(2)).expect("first frame");
        let wait = s
            .next_frame_in(Instant::now())
            .expect("more frames to come");
        assert!(
            wait > Duration::ZERO && wait <= step + PACE_SLACK,
            "the next frame is {wait:?} away"
        );
        std::thread::sleep(wait + Duration::from_millis(40));
        assert_eq!(
            s.next_frame_in(Instant::now()),
            Some(Duration::ZERO),
            "it is there now"
        );
        assert!(s.poll(Instant::now()).unwrap().is_some());

        // played out: nothing more to wait for
        let mut s = source(2, 5, false);
        let end = Instant::now() + Duration::from_secs(2);
        while Instant::now() < end && !s.sync.lock().ended {
            let _ = s.poll(Instant::now());
            std::thread::sleep(Duration::from_millis(2));
        }
        let _ = s.poll(Instant::now()); // the last frame, if it wasn't taken yet
        assert_eq!(s.next_frame_in(Instant::now()), None);
    }

    #[test]
    fn the_target_size_reaches_the_decoder() {
        let mut s = source(1000, 5, true);
        let alpha = |f: &Frame| match &f.data {
            crate::frame::FrameData::Cpu(c) => c.pixels[3],
            #[allow(unreachable_patterns)]
            _ => 0,
        };
        let first = wait_frame(&mut s, Duration::from_secs(2)).expect("frame");
        assert_eq!(alpha(&first), 255, "no target yet");
        s.set_target(7, 9);
        let end = Instant::now() + Duration::from_secs(2);
        let mut seen = 255;
        while Instant::now() < end && seen != 7 {
            if let Some(f) = wait_frame(&mut s, Duration::from_millis(200)) {
                seen = alpha(&f);
            }
        }
        assert_eq!(seen, 7, "frames decoded after set_target carry it");
    }

    #[test]
    fn a_refusal_of_video_memory_reaches_the_decoder() {
        let mut s = source(1000, 5, true);
        let red = |f: &Frame| match &f.data {
            FrameData::Cpu(c) => c.pixels[2],
            #[allow(unreachable_patterns)]
            _ => 255,
        };
        // the fake decoder's frames are grey until it is told, then their red is 0;
        // skip the first frames, whose grey is still near black
        let end = Instant::now() + Duration::from_secs(2);
        let mut seen = 0;
        while Instant::now() < end && seen == 0 {
            seen = wait_frame(&mut s, Duration::from_millis(200)).map_or(0, |f| red(&f));
        }
        assert_ne!(seen, 0, "frames as the decoder makes them");
        s.refuse_video_memory();
        let end = Instant::now() + Duration::from_secs(2);
        while Instant::now() < end && seen != 0 {
            seen = wait_frame(&mut s, Duration::from_millis(200)).map_or(seen, |f| red(&f));
        }
        assert_eq!(
            seen, 0,
            "frames decoded after the refusal come the other way"
        );
    }

    #[test]
    fn a_video_opened_ahead_of_time_starts_from_its_first_frame_when_shown() {
        let step = Duration::from_millis(50);
        let pipe = Pipeline::new(
            Box::new(FakeDemux::new(50, step)),
            Box::new(FakeDecoder::default()),
            false,
        );
        let mut s = VideoSource::spawn(pipe, 1.0, 0, "early".into()).unwrap();
        // the loader takes the first frame; the first capture comes a while later
        let first = wait_frame(&mut s, Duration::from_secs(2)).expect("first frame");
        assert_eq!(number(&first), 0);
        std::thread::sleep(IDLE_AFTER + step * 4);
        s.shown();
        let shown = Instant::now();
        assert!(
            s.poll(shown).unwrap().is_none(),
            "the video didn't play on unseen: still its first frame"
        );
        let next = wait_frame(&mut s, Duration::from_secs(2)).expect("it plays once shown");
        assert_eq!(number(&next), 1, "the frame after the first one");
        assert!(
            shown.elapsed() + Duration::from_millis(5) >= step,
            "the first frame stays up for its time, not {:?}",
            shown.elapsed()
        );
    }

    #[test]
    fn a_still_with_a_longer_track_is_not_handed_out_again_every_frame() {
        let ms = Duration::from_millis;
        // a single picture with a minute of a song under it, the picture 40 ms long
        let pipe = Pipeline::new(
            Box::new(Tracks::new(1, ms(40), ms(60008), Some(ms(40)), true)),
            Box::new(FakeDecoder::default()),
            true,
        );
        let mut s = shown(pipe, "still");
        wait_frame(&mut s, Duration::from_secs(2)).expect("the picture");
        // Single-frame looped cover freezes on frame 0 (0% CPU/GPU, next_frame_in = None).
        let end = Instant::now() + Duration::from_secs(2);
        while Instant::now() < end && !s.sync.lock().frozen {
            std::thread::sleep(ms(2));
        }
        assert!(s.sync.lock().frozen, "1-frame loop must freeze");
        assert_eq!(s.next_frame_in(Instant::now()), None);
        let before = s.sync.lock().generation;
        let end = Instant::now() + ms(300);
        while Instant::now() < end {
            assert!(
                s.poll(Instant::now()).unwrap().is_none(),
                "handed out again"
            );
            std::thread::sleep(ms(10));
        }
        assert_eq!(s.sync.lock().generation, before);
    }

    /// Decodes `left` packets, then fails.
    struct Breaks {
        inner: FakeDecoder,
        left: u32,
    }
    impl pipeline::Decoder for Breaks {
        fn name(&self) -> &'static str {
            "breaks"
        }
        fn decode(
            &mut self,
            p: &pipeline::Packet,
        ) -> pipeline::PipeResult<Vec<pipeline::DecodedFrame>> {
            if self.left == 0 {
                return Err("broke".into());
            }
            self.left -= 1;
            self.inner.decode(p)
        }
        fn flush(&mut self) -> pipeline::PipeResult<Vec<pipeline::DecodedFrame>> {
            self.inner.flush()
        }
        fn reset(&mut self) {
            self.inner.reset();
        }
    }

    #[test]
    fn an_error_after_the_first_frames_is_reported() {
        let pipe = Pipeline::new(
            Box::new(FakeDemux::new(100, Duration::from_millis(5))),
            Box::new(Breaks {
                inner: FakeDecoder::default(),
                left: 4,
            }),
            true,
        );
        let mut s = shown(pipe, "breaks");
        let end = Instant::now() + Duration::from_secs(2);
        while Instant::now() < end {
            {
                let mut st = s.sync.lock();
                if st.error.is_some() {
                    break;
                }
                st.watched = Some(Instant::now());
            }
            s.sync.cv.notify_all();
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(s.sync.lock().generation > 0, "frames came first");
        assert!(s.sync.lock().error.is_some(), "then the decoder broke");
        // Every frame there was has been taken: the picture would stand still for good. The
        // shim is told to repaint at most once so `poll()` reports the error, then
        // `next_frame_in` returns `None` forever (no 42 Hz spin).
        s.sent = s.sync.lock().generation;
        assert_eq!(s.next_frame_in(Instant::now()), Some(Duration::ZERO));
        assert_eq!(s.next_frame_in(Instant::now()), None);
        let err = s.poll(Instant::now()).expect_err("the error");
        assert!(err.to_string().contains("broke"), "{err}");
        assert_eq!(s.next_frame_in(Instant::now()), None);
    }

    /// Counts how often it is told nobody watches.
    struct CountsIdle(FakeDecoder, Arc<std::sync::atomic::AtomicUsize>);
    impl pipeline::Decoder for CountsIdle {
        fn name(&self) -> &'static str {
            "counts idle"
        }
        fn decode(
            &mut self,
            p: &pipeline::Packet,
        ) -> pipeline::PipeResult<Vec<pipeline::DecodedFrame>> {
            self.0.decode(p)
        }
        fn flush(&mut self) -> pipeline::PipeResult<Vec<pipeline::DecodedFrame>> {
            self.0.flush()
        }
        fn reset(&mut self) {
            self.0.reset();
        }
        fn idle(&mut self) {
            self.1.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }

    #[test]
    fn waiting_for_a_frame_a_long_way_off_stops_when_nobody_watches() {
        use std::sync::atomic::Ordering::SeqCst;
        let idles = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let pipe = Pipeline::new(
            Box::new(FakeDemux::new(2, Duration::from_secs(10))),
            Box::new(CountsIdle(FakeDecoder::default(), Arc::clone(&idles))),
            false,
        );
        let mut s = shown(pipe, "far");
        wait_frame(&mut s, Duration::from_secs(2)).expect("first frame");
        let before = idles.load(SeqCst);
        // nobody asks any more, long before the next frame is due
        let deadline = Instant::now() + IDLE_AFTER + Duration::from_secs(1);
        while Instant::now() < deadline && idles.load(SeqCst) == before {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(idles.load(SeqCst) > before, "the decoder was told");
        // asked again: the frame waiting for its time comes now, the clock goes on from it
        let next = wait_frame(&mut s, Duration::from_secs(5)).expect("the next frame");
        assert_eq!(number(&next), 1);
    }

    /// The fake decoder's frames in video memory: no memory and no fds, the number as the
    /// buffer, and a log of what is let go and when it is told nobody watches.
    #[cfg(target_os = "linux")]
    struct InVideoMemory(FakeDecoder, Arc<Mutex<Vec<String>>>);
    #[cfg(target_os = "linux")]
    impl InVideoMemory {
        fn moved(&self, frames: Vec<DecodedFrame>) -> Vec<DecodedFrame> {
            let to_gpu = |f: DecodedFrame| {
                let FrameData::Cpu(c) = f.data else {
                    return f;
                };
                let (n, log) = (c.pixels[0], Arc::clone(&self.1));
                let release = move || log.lock().unwrap().push(format!("let go of {n}"));
                let data = FrameData::DmaBuf(Arc::new(crate::frame::DmaBufFrame {
                    width: c.width,
                    height: c.height,
                    fourcc: 0,
                    modifier: 0,
                    planes: Vec::new(),
                    buffer: n.into(),
                    color_matrix: 0,
                    color_range: 0,
                    is_opaque_fd: false,
                    release: Some(Box::new(release)),
                }));
                DecodedFrame { pts: f.pts, data }
            };
            frames.into_iter().map(to_gpu).collect()
        }
    }
    #[cfg(target_os = "linux")]
    impl pipeline::Decoder for InVideoMemory {
        fn name(&self) -> &'static str {
            "in video memory"
        }
        fn decode(
            &mut self,
            p: &pipeline::Packet,
        ) -> pipeline::PipeResult<Vec<pipeline::DecodedFrame>> {
            let frames = self.0.decode(p)?;
            Ok(self.moved(frames))
        }
        fn flush(&mut self) -> pipeline::PipeResult<Vec<pipeline::DecodedFrame>> {
            let frames = self.0.flush()?;
            Ok(self.moved(frames))
        }
        fn reset(&mut self) {
            self.0.reset();
        }
        fn idle(&mut self) {
            self.1.lock().unwrap().push("idle".into());
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_frame_in_video_memory_is_let_go_before_a_long_sleep() {
        // (looped, frames 10 s apart, the frame shown when watching comes back)
        for (looped, frames, next) in [(true, 3, 2), (false, 2, 1)] {
            let log = Arc::new(Mutex::new(Vec::new()));
            let pipe = Pipeline::new(
                Box::new(FakeDemux::new(frames, Duration::from_secs(10))),
                Box::new(InVideoMemory(FakeDecoder::default(), Arc::clone(&log))),
                looped,
            );
            let mut s = shown(pipe, "far, in video memory");
            let first = wait_frame(&mut s, Duration::from_secs(2)).expect("first frame");
            assert_eq!(number(&first), 0);
            // Ignore any initial `idle` logged if the worker started before `wait_frame`'s
            // first `poll()` marked the source watched.
            log.lock().unwrap().clear();
            // nobody asks any more while frame 1 waits for its time
            let deadline = Instant::now() + IDLE_AFTER + Duration::from_secs(1);
            while Instant::now() < deadline && !log.lock().unwrap().iter().any(|e| e == "idle") {
                std::thread::sleep(Duration::from_millis(10));
            }
            let seen = log.lock().unwrap().clone();
            let at = |what: &str| seen.iter().rposition(|e| e == what);
            let (let_go, idle) = (at("let go of 1"), at("idle"));
            assert!(idle.is_some(), "the decoder was told: {seen:?}");
            if looped {
                // let go of first, so the decoder can take its buffer back
                assert!(let_go.is_some() && idle > let_go, "{seen:?}");
            } else {
                // kept: it is the last frame, which stays up once the video has ended
                assert_eq!(let_go, None, "{seen:?}");
            }
            // asked again
            let next_one = wait_frame(&mut s, Duration::from_secs(5)).expect("the next frame");
            assert_eq!(number(&next_one), next, "looped: {looped}");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cold_open_in_video_memory_keeps_first_frame_and_idle_drops_unpolled_frame() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let pipe = Pipeline::new(
            Box::new(FakeDemux::new(10, Duration::from_millis(5))),
            Box::new(InVideoMemory(FakeDecoder::default(), Arc::clone(&log))),
            true,
        );
        // Cold open without calling `shown()` yet (matches Loader::load).
        let mut s = VideoSource::spawn(pipe, 1.0, 0, "cold, in video memory".into()).unwrap();
        let first = match s.poll(Instant::now()).unwrap() {
            Some(f) => f,
            None => {
                // Give the worker time to publish frame 0 and loop back to its idle check.
                std::thread::sleep(Duration::from_millis(40));
                wait_frame(&mut s, Duration::from_secs(1))
                    .expect("frame 0 must not be dropped before poll")
            }
        };
        assert_eq!(number(&first), 0);

        // Once shown, let subsequent frames publish into `st.latest` unpolled, then go idle.
        s.shown();
        let deadline = Instant::now() + IDLE_AFTER + Duration::from_secs(1);
        while Instant::now() < deadline {
            let seen = log.lock().unwrap();
            let last_idle = seen.iter().rposition(|e| e == "idle");
            let last_drop = seen.iter().rposition(|e| e.starts_with("let go of "));
            if last_idle.is_some() && last_drop.is_some() && last_idle > last_drop {
                break;
            }
            drop(seen);
            std::thread::sleep(Duration::from_millis(10));
        }
        let seen = log.lock().unwrap().clone();
        let last_idle = seen.iter().rposition(|e| e == "idle");
        let last_drop = seen.iter().rposition(|e| e.starts_with("let go of "));
        assert!(
            last_idle.is_some() && last_drop.is_some() && last_idle > last_drop,
            "expected unpolled dmabuf frame to be released before idle: {seen:?}"
        );
        // After dropping unpolled `st.latest`, next_frame_in must not claim a frame is ready now.
        assert_ne!(
            s.next_frame_in(Instant::now()),
            Some(Duration::ZERO),
            "no ready frame remains in st.latest after idle drop"
        );
        // Resuming produces a fresh frame cleanly.
        let resumed = wait_frame(&mut s, Duration::from_secs(2)).expect("resumed frame");
        assert!(number(&resumed) > 0);
    }

    /// A frame, then one at the end of time.
    struct Jumps {
        info: pipeline::VideoInfo,
        read: u8,
    }
    impl pipeline::Demuxer for Jumps {
        fn info(&self) -> &pipeline::VideoInfo {
            &self.info
        }
        fn next_packet(&mut self) -> pipeline::PipeResult<Option<pipeline::Packet>> {
            let pts = match self.read {
                0 => Duration::ZERO,
                1 => Duration::MAX,
                _ => return Ok(None),
            };
            self.read += 1;
            Ok(Some(pipeline::Packet {
                pts,
                keyframe: pts.is_zero(),
                data: vec![self.read - 1],
            }))
        }
        fn rewind(&mut self) -> pipeline::PipeResult<()> {
            self.read = 0;
            Ok(())
        }
    }

    #[test]
    fn timestamps_out_of_range_do_not_break_the_video() {
        let info = FakeDemux::new(1, Duration::from_millis(40)).info().clone();
        let pipe = Pipeline::new(
            Box::new(Jumps { info, read: 0 }),
            Box::new(FakeDecoder::default()),
            true,
        );
        // slowed down, the time between the two frames is twice as far out of range
        let mut s = VideoSource::spawn(pipe, 0.5, 0, "jumps".into()).unwrap();
        s.shown();
        wait_frame(&mut s, Duration::from_secs(2)).expect("first frame");
        let end = Instant::now() + Duration::from_millis(300);
        while Instant::now() < end {
            if let Err(e) = s.poll(Instant::now()) {
                panic!("{e}");
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(s.sync.lock().error, None, "the thread is still there");
        let t = Instant::now();
        drop(s);
        assert!(
            t.elapsed() < Duration::from_millis(500),
            "still waiting for it"
        );
    }

    #[test]
    fn drop_joins_thread_quickly() {
        let mut s = source(1000, 1000, true); // long gaps between frames
        wait_frame(&mut s, Duration::from_secs(2));
        let t = Instant::now();
        drop(s);
        assert!(
            t.elapsed() < Duration::from_millis(500),
            "drop must not wait for next frame"
        );
    }

    #[test]
    fn no_loop_keeps_last_frame_and_stops() {
        let mut s = source(3, 5, false);
        let mut last = None;
        let end = Instant::now() + Duration::from_secs(2);
        while Instant::now() < end && !s.sync.lock().ended {
            if let Some(f) = s.poll(Instant::now()).unwrap() {
                last = Some(f.generation);
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(s.sync.lock().ended);
        // on a busy machine it may have played out between two polls: the last frame is
        // still there to take
        if let Some(f) = s.poll(Instant::now()).unwrap() {
            last = Some(f.generation);
        }
        assert!(last.is_some());
    }

    #[test]
    fn no_loop_drops_decoder_on_end_while_source_stays_alive() {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct TracksDrop(FakeDecoder, Arc<AtomicBool>);
        impl Drop for TracksDrop {
            fn drop(&mut self) {
                self.1.store(true, Ordering::SeqCst);
            }
        }
        impl pipeline::Decoder for TracksDrop {
            fn name(&self) -> &'static str {
                "tracks drop"
            }
            fn decode(
                &mut self,
                p: &pipeline::Packet,
            ) -> pipeline::PipeResult<Vec<pipeline::DecodedFrame>> {
                self.0.decode(p)
            }
            fn flush(&mut self) -> pipeline::PipeResult<Vec<pipeline::DecodedFrame>> {
                self.0.flush()
            }
            fn reset(&mut self) {
                self.0.reset();
            }
        }

        let dropped = Arc::new(AtomicBool::new(false));
        let pipe = Pipeline::new(
            Box::new(FakeDemux::new(2, Duration::from_millis(5))),
            Box::new(TracksDrop(FakeDecoder::default(), Arc::clone(&dropped))),
            false,
        );
        let mut s = shown(pipe, "end-drop");
        let end = Instant::now() + Duration::from_secs(2);
        while Instant::now() < end && !s.sync.lock().ended {
            let _ = s.poll(Instant::now()).unwrap();
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(s.sync.lock().ended, "video must finish");
        assert!(
            dropped.load(Ordering::SeqCst),
            "decoder must be dropped immediately on Next::End before VideoSource drops"
        );
        // Drain the final frame if it was published right before `ended` became true.
        let _ = s.poll(Instant::now()).unwrap();
        assert_eq!(s.next_frame_in(Instant::now()), None);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn refuse_video_memory_wakes_sleep_without_publishing_stale_dmabuf() {
        let log = Arc::new(Mutex::new(Vec::new()));
        struct SwitchableGpu {
            inner: FakeDecoder,
            log: Arc<Mutex<Vec<String>>>,
            cpu: bool,
        }
        impl pipeline::Decoder for SwitchableGpu {
            fn name(&self) -> &'static str {
                "switchable"
            }
            fn decode(
                &mut self,
                p: &pipeline::Packet,
            ) -> pipeline::PipeResult<Vec<pipeline::DecodedFrame>> {
                let frames = self.inner.decode(p)?;
                if self.cpu {
                    return Ok(frames);
                }
                Ok(InVideoMemory(FakeDecoder::default(), Arc::clone(&self.log)).moved(frames))
            }
            fn flush(&mut self) -> pipeline::PipeResult<Vec<pipeline::DecodedFrame>> {
                let frames = self.inner.flush()?;
                if self.cpu {
                    return Ok(frames);
                }
                Ok(InVideoMemory(FakeDecoder::default(), Arc::clone(&self.log)).moved(frames))
            }
            fn reset(&mut self) {
                self.inner.reset();
            }
            fn refuse_video_memory(&mut self) {
                self.cpu = true;
                self.inner.refuse_video_memory();
            }
        }

        let pipe = Pipeline::new(
            Box::new(FakeDemux::new(20, Duration::from_secs(5))),
            Box::new(SwitchableGpu {
                inner: FakeDecoder::default(),
                log,
                cpu: false,
            }),
            true,
        );
        let mut s = shown(pipe, "refuse-during-sleep");
        let first = wait_frame(&mut s, Duration::from_secs(2)).expect("first frame");
        assert!(matches!(first.data, FrameData::DmaBuf(_)));

        // Wait until worker is sleeping on frame 1 (due in 5s).
        let deadline = Instant::now() + Duration::from_secs(1);
        while Instant::now() < deadline && s.sync.lock().next_due.is_none() {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(s.sync.lock().next_due.is_some());

        // Refusing video memory must wake the sleep immediately and discard the stale
        // DMA-BUF frame instead of publishing it.
        s.refuse_video_memory();
        let deadline = Instant::now() + Duration::from_millis(500);
        while Instant::now() < deadline {
            if let Some(f) = s.poll(Instant::now()).unwrap() {
                assert!(
                    matches!(f.data, FrameData::Cpu(_)),
                    "must never publish stale DMA-BUF after refuse_video_memory"
                );
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn soft_idle_forces_immediate_decoder_idle_and_drains_evicted_buffers() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct EvictingDecoder {
            inner: FakeDecoder,
            idles: Arc<AtomicUsize>,
            evicted: Vec<u64>,
        }
        impl pipeline::Decoder for EvictingDecoder {
            fn name(&self) -> &'static str {
                "evicting"
            }
            fn decode(
                &mut self,
                p: &pipeline::Packet,
            ) -> pipeline::PipeResult<Vec<pipeline::DecodedFrame>> {
                self.inner.decode(p)
            }
            fn flush(&mut self) -> pipeline::PipeResult<Vec<pipeline::DecodedFrame>> {
                self.inner.flush()
            }
            fn reset(&mut self) {
                self.inner.reset();
            }
            fn idle(&mut self) {
                self.idles.fetch_add(1, Ordering::SeqCst);
                self.evicted.push(42);
            }
            fn take_evicted_buffers(&mut self) -> Vec<u64> {
                std::mem::take(&mut self.evicted)
            }
        }

        let idles = Arc::new(AtomicUsize::new(0));
        let pipe = Pipeline::new(
            Box::new(FakeDemux::new(10, Duration::from_secs(5))),
            Box::new(EvictingDecoder {
                inner: FakeDecoder::default(),
                idles: Arc::clone(&idles),
                evicted: Vec::new(),
            }),
            true,
        );
        let mut s = shown(pipe, "soft-idle");
        wait_frame(&mut s, Duration::from_secs(2)).expect("first frame");
        let before = idles.load(Ordering::SeqCst);
        s.idle(true);
        let deadline = Instant::now() + Duration::from_millis(300);
        while Instant::now() < deadline && idles.load(Ordering::SeqCst) == before {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            idles.load(Ordering::SeqCst) > before,
            "soft idle must run immediately without waiting for IDLE_AFTER"
        );
        assert!(s.take_evicted_buffers().contains(&42));
    }

    #[test]
    fn duplicate_cpu_frames_skip_generation_bump_and_publish_on_change() {
        // 32x32 BGRA = 4096 bytes (>= 64 * 8) so both Stage 1 probes and Stage 2 exact
        // compare run. Frames 0..=4 are identical; frame 5 flips 1 byte at an interior
        // offset (byte 17, between probe offsets) to verify Stage 2 catches subtle diffs.
        struct DupDecoder;
        impl pipeline::Decoder for DupDecoder {
            fn name(&self) -> &'static str {
                "dup"
            }
            fn decode(
                &mut self,
                p: &pipeline::Packet,
            ) -> pipeline::PipeResult<Vec<pipeline::DecodedFrame>> {
                let mut pixels = vec![42u8; 32 * 32 * 4];
                if p.data[0] >= 5 {
                    pixels[17] = 99;
                }
                Ok(vec![DecodedFrame {
                    pts: p.pts,
                    data: FrameData::Cpu(CpuFrame::from_bgra_opaque(32, 32, pixels.into())),
                }])
            }
            fn flush(&mut self) -> pipeline::PipeResult<Vec<pipeline::DecodedFrame>> {
                Ok(Vec::new())
            }
            fn reset(&mut self) {}
        }

        let pipe = Pipeline::new(
            Box::new(FakeDemux::new(6, Duration::from_millis(15))),
            Box::new(DupDecoder),
            false,
        );
        let mut s = shown(pipe, "dup");
        // Keep the first frame alive in our local binding (just like `Registry::Cover.current`)
        // so the worker's `Weak<[u8]>` stays upgradeable across all duplicate frames.
        let first = wait_frame(&mut s, Duration::from_secs(2)).expect("frame 0");
        assert_eq!(first.generation, 1);

        let mut changed = None;
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline && !s.sync.lock().ended {
            if let Some(f) = s.poll(Instant::now()).unwrap() {
                changed = Some(f);
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        if let Some(f) = s.poll(Instant::now()).unwrap() {
            changed = Some(f);
        }
        assert!(s.sync.lock().ended);
        let changed = changed.expect("changed frame 5 must be published");
        assert_eq!(
            changed.generation, 2,
            "frames 1..=4 must be skipped without bumping generation"
        );
        let FrameData::Cpu(c) = &changed.data else {
            panic!("expected CPU frame");
        };
        assert_eq!(c.pixels[17], 99);
        drop(first);
    }

    #[test]
    fn single_frame_loop_freezes_at_zero_decode_and_redecodes_on_target_change() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountsDecode(FakeDecoder, Arc<AtomicUsize>);
        impl pipeline::Decoder for CountsDecode {
            fn name(&self) -> &'static str {
                "counts decode"
            }
            fn decode(
                &mut self,
                p: &pipeline::Packet,
            ) -> pipeline::PipeResult<Vec<pipeline::DecodedFrame>> {
                self.1.fetch_add(1, Ordering::SeqCst);
                self.0.decode(p)
            }
            fn flush(&mut self) -> pipeline::PipeResult<Vec<pipeline::DecodedFrame>> {
                self.0.flush()
            }
            fn reset(&mut self) {
                self.0.reset();
            }
            fn set_target(&mut self, width: u32, height: u32) {
                self.0.set_target(width, height);
            }
        }

        let decodes = Arc::new(AtomicUsize::new(0));
        let pipe = Pipeline::new(
            Box::new(FakeDemux::new(1, Duration::from_millis(20))),
            Box::new(CountsDecode(FakeDecoder::default(), Arc::clone(&decodes))),
            true,
        );
        let mut s = shown(pipe, "freeze");
        let first = wait_frame(&mut s, Duration::from_secs(2)).expect("frame 0");
        let FrameData::Cpu(c0) = &first.data else {
            panic!("expected CPU frame");
        };
        assert_eq!(c0.pixels[3], 255);

        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline && !s.sync.lock().frozen {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(s.sync.lock().frozen);
        assert_eq!(s.next_frame_in(Instant::now()), None);
        assert_eq!(decodes.load(Ordering::SeqCst), 1);

        // Across 6 loop periods (120 ms vs 20 ms step), zero re-decodes and zero bumps.
        std::thread::sleep(Duration::from_millis(120));
        assert_eq!(decodes.load(Ordering::SeqCst), 1);
        assert_eq!(s.sync.lock().generation, 1);

        // Changing target size unfreezes, re-decodes frame 0 once, and re-freezes.
        s.set_target(9, 9);
        let resized = wait_frame(&mut s, Duration::from_secs(2)).expect("resized frame 0");
        let FrameData::Cpu(c1) = &resized.data else {
            panic!("expected CPU frame");
        };
        assert_eq!(c1.pixels[3], 9);
        assert_eq!(decodes.load(Ordering::SeqCst), 2);

        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline && !s.sync.lock().frozen {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(s.sync.lock().frozen);
        assert_eq!(s.next_frame_in(Instant::now()), None);
    }

    #[test]
    fn soon_backoff_ramps_resets_and_st_error_returns_none() {
        let sync = Arc::new(Sync {
            state: Mutex::new(Shared::default()),
            cv: Condvar::new(),
            cancel: AtomicBool::new(false),
        });
        let mut s = VideoSource {
            sync: Arc::clone(&sync),
            worker: None,
            sent: 0,
            error_notified: false,
            path: "unit".into(),
        };
        let now = Instant::now();

        // Missing or past `next_due` ramps 4 -> 8 -> 16 -> 16 ms.
        assert_eq!(s.next_frame_in(now), Some(Duration::from_millis(4)));
        assert_eq!(s.next_frame_in(now), Some(Duration::from_millis(8)));
        assert_eq!(s.next_frame_in(now), Some(Duration::from_millis(16)));
        assert_eq!(s.next_frame_in(now), Some(Duration::from_millis(16)));

        // Future `next_due` resets the miss streak, adds PACE_SLACK (+300 us), and clamps
        // to KEEPALIVE_MAX.
        sync.lock().next_due = Some(now + Duration::from_millis(30));
        assert_eq!(
            s.next_frame_in(now),
            Some(Duration::from_millis(30) + PACE_SLACK)
        );
        sync.lock().next_due = Some(now + Duration::from_secs(10));
        assert_eq!(s.next_frame_in(now), Some(KEEPALIVE_MAX));

        // After reset, a miss starts back at 4 ms.
        sync.lock().next_due = Some(now);
        assert_eq!(s.next_frame_in(now), Some(Duration::from_millis(4)));

        // Permanent `st.error`: once `poll()` reports it, `next_frame_in` returns `None`.
        sync.lock().error = Some("fatal decode error".into());
        assert!(s.poll(now).is_err());
        assert_eq!(s.next_frame_in(now), None);
        assert_eq!(s.next_frame_in(now), None);
    }

    #[test]
    fn gpu_duplicate_ready_skip_preserves_frame_gap_without_pump_freeze() {
        use std::collections::VecDeque;

        // Paced decoder whose packets 1..=7 are skipped as GPU duplicates (210 ms hold),
        // followed by new frames 8 and 9 at 30 ms intervals.
        struct PacedHold {
            queued: VecDeque<pipeline::Packet>,
        }
        impl pipeline::Decoder for PacedHold {
            fn name(&self) -> &'static str {
                "paced-hold"
            }
            fn decode(
                &mut self,
                p: &pipeline::Packet,
            ) -> pipeline::PipeResult<Vec<pipeline::DecodedFrame>> {
                self.queued.push_back(p.clone());
                Ok(Vec::new())
            }
            fn flush(&mut self) -> pipeline::PipeResult<Vec<pipeline::DecodedFrame>> {
                Ok(Vec::new())
            }
            fn reset(&mut self) {
                self.queued.clear();
            }
            fn peek_ready_pts(&self) -> Option<Duration> {
                self.queued.front().map(|p| p.pts)
            }
            fn convert_ready(
                &mut self,
                out: &mut VecDeque<pipeline::DecodedFrame>,
            ) -> pipeline::PipeResult<bool> {
                let Some(p) = self.queued.pop_front() else {
                    return Ok(false);
                };
                if (1..=7).contains(&p.data[0]) {
                    return Ok(false);
                }
                let v = p.data[0];
                out.push_back(DecodedFrame {
                    pts: p.pts,
                    data: FrameData::Cpu(CpuFrame::from_bgra_opaque(
                        1,
                        1,
                        vec![v, v, v, 255].into(),
                    )),
                });
                Ok(true)
            }
        }

        let step = Duration::from_millis(30);
        let pipe = Pipeline::new(
            Box::new(FakeDemux::new(10, step)),
            Box::new(PacedHold {
                queued: VecDeque::new(),
            }),
            false,
        );
        let mut s = shown(pipe, "paced-hold");
        let f0 = wait_frame(&mut s, Duration::from_secs(2)).expect("frame 0");
        assert_eq!(f0.generation, 1);

        // Wait for frame 8 (after the 7 skipped duplicate frames): generation must be 2
        // (frames 1..=7 skipped) and next_frame_in() must reflect the ~30 ms frame gap,
        // NOT the 240 ms hold span.
        let f8 = wait_frame(&mut s, Duration::from_secs(2)).expect("frame 8");
        assert_eq!(f8.generation, 2);
        assert_eq!(number(&f8), 8);
        let wait = s
            .next_frame_in(Instant::now())
            .expect("frame 9 still upcoming");
        assert!(
            wait <= step + PACE_SLACK + Duration::from_millis(10),
            "next_frame_in after hold must stay near 1 frame step, got {wait:?}"
        );
    }

    #[test]
    fn fps_cap_drops_paced_ready_frames_without_convert_and_keeps_realtime_cadence() {
        use std::collections::VecDeque;
        use std::sync::atomic::{AtomicU32, Ordering};

        struct PacedCapped {
            queued: VecDeque<pipeline::Packet>,
            converts: Arc<AtomicU32>,
            drops: Arc<AtomicU32>,
        }
        impl pipeline::Decoder for PacedCapped {
            fn name(&self) -> &'static str {
                "paced-capped"
            }
            fn decode(
                &mut self,
                p: &pipeline::Packet,
            ) -> pipeline::PipeResult<Vec<pipeline::DecodedFrame>> {
                self.queued.push_back(p.clone());
                Ok(Vec::new())
            }
            fn flush(&mut self) -> pipeline::PipeResult<Vec<pipeline::DecodedFrame>> {
                Ok(Vec::new())
            }
            fn reset(&mut self) {
                self.queued.clear();
            }
            fn peek_ready_pts(&self) -> Option<Duration> {
                self.queued.front().map(|p| p.pts)
            }
            fn convert_ready(
                &mut self,
                out: &mut VecDeque<pipeline::DecodedFrame>,
            ) -> pipeline::PipeResult<bool> {
                let Some(p) = self.queued.pop_front() else {
                    return Ok(false);
                };
                self.converts.fetch_add(1, Ordering::SeqCst);
                let v = p.data[0];
                out.push_back(DecodedFrame {
                    pts: p.pts,
                    data: FrameData::Cpu(CpuFrame::from_bgra_opaque(
                        1,
                        1,
                        vec![v, v, v, 255].into(),
                    )),
                });
                Ok(true)
            }
            fn drop_ready(&mut self) -> pipeline::PipeResult<bool> {
                if self.queued.pop_front().is_some() {
                    self.drops.fetch_add(1, Ordering::SeqCst);
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
        }

        // 50 fps (20 ms step, 6 frames: 0, 20, 40, 60, 80, 100 ms) capped to 25 fps (40 ms).
        let converts = Arc::new(AtomicU32::new(0));
        let drops = Arc::new(AtomicU32::new(0));
        let pipe = Pipeline::new(
            Box::new(FakeDemux::new(6, Duration::from_millis(20))),
            Box::new(PacedCapped {
                queued: VecDeque::new(),
                converts: Arc::clone(&converts),
                drops: Arc::clone(&drops),
            }),
            false,
        );
        let mut s = VideoSource::spawn(pipe, 1.0, 25, "paced-cap".into()).unwrap();
        s.shown();

        let mut seen = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline && !s.sync.lock().ended {
            if let Some(f) = s.poll(Instant::now()).unwrap() {
                seen.push(number(&f));
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        if let Some(f) = s.poll(Instant::now()).unwrap() {
            seen.push(number(&f));
        }
        assert!(s.sync.lock().ended);
        assert_eq!(converts.load(Ordering::SeqCst), 3, "only frames 0, 2, 4");
        assert_eq!(drops.load(Ordering::SeqCst), 3, "frames 1, 3, 5 dropped");
        assert!(
            seen.iter().all(|&n| n % 2 == 0),
            "no odd frame should ever be converted/published: {seen:?}"
        );
    }

    #[test]
    fn fps_cap_on_non_paced_decoder_skips_intermediate_frames_and_passes_slower_streams() {
        // 50 fps (20 ms) capped to 25 fps -> keeps only even frames (0, 2, 4).
        let pipe = Pipeline::new(
            Box::new(FakeDemux::new(6, Duration::from_millis(20))),
            Box::new(FakeDecoder::default()),
            false,
        );
        let mut s = VideoSource::spawn(pipe, 1.0, 25, "cap-down".into()).unwrap();
        s.shown();
        let mut seen = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline && !s.sync.lock().ended {
            if let Some(f) = s.poll(Instant::now()).unwrap() {
                seen.push(number(&f));
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        if let Some(f) = s.poll(Instant::now()).unwrap() {
            seen.push(number(&f));
        }
        assert!(s.sync.lock().ended);
        assert_eq!(seen, vec![0, 2, 4]);

        // Slower stream: 20 fps (50 ms) under 30 fps cap -> every frame passes untouched.
        let pipe = Pipeline::new(
            Box::new(FakeDemux::new(4, Duration::from_millis(50))),
            Box::new(FakeDecoder::default()),
            false,
        );
        let mut s = VideoSource::spawn(pipe, 1.0, 30, "cap-pass".into()).unwrap();
        s.shown();
        let mut seen = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline && !s.sync.lock().ended {
            if let Some(f) = s.poll(Instant::now()).unwrap() {
                seen.push(number(&f));
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        if let Some(f) = s.poll(Instant::now()).unwrap() {
            seen.push(number(&f));
        }
        assert!(s.sync.lock().ended);
        assert_eq!(seen, vec![0, 1, 2, 3]);
    }

    #[test]
    fn wait_first_frame_wakes_immediately_on_condvar_and_respects_cancel() {
        let pipe = Pipeline::new(
            Box::new(FakeDemux::new(4, Duration::from_millis(30))),
            Box::new(FakeDecoder::default()),
            true,
        );
        let mut s = VideoSource::spawn(pipe, 1.0, 0, "condvar-first".into()).unwrap();
        let cancel = AtomicBool::new(false);
        let t0 = Instant::now();
        let first = s
            .wait_first_frame(t0 + Duration::from_secs(2), &cancel)
            .unwrap()
            .expect("first frame");
        assert_eq!(number(&first), 0);
        assert!(
            t0.elapsed() < Duration::from_millis(500),
            "wait_first_frame must wake on condvar without delay: {:?}",
            t0.elapsed()
        );

        // Pre-set cancel returns Ok(None) immediately without waiting for deadline.
        let pipe = Pipeline::new(
            Box::new(FakeDemux::new(4, Duration::from_millis(30))),
            Box::new(SlowDecoder(FakeDecoder::default())),
            true,
        );
        let mut s = VideoSource::spawn(pipe, 1.0, 0, "condvar-cancel".into()).unwrap();
        let cancel = AtomicBool::new(true);
        let t0 = Instant::now();
        assert!(
            s.wait_first_frame(t0 + Duration::from_secs(5), &cancel)
                .unwrap()
                .is_none()
        );
        assert!(t0.elapsed() < Duration::from_millis(100));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn stale_unpolled_dmabuf_is_released_before_finish_ready_conversion() {
        use std::collections::VecDeque;

        struct PacedDmaBuf {
            queued: VecDeque<pipeline::Packet>,
            log: Arc<Mutex<Vec<String>>>,
        }
        impl pipeline::Decoder for PacedDmaBuf {
            fn name(&self) -> &'static str {
                "paced-dmabuf"
            }
            fn decode(
                &mut self,
                p: &pipeline::Packet,
            ) -> pipeline::PipeResult<Vec<pipeline::DecodedFrame>> {
                self.queued.push_back(p.clone());
                Ok(Vec::new())
            }
            fn flush(&mut self) -> pipeline::PipeResult<Vec<pipeline::DecodedFrame>> {
                Ok(Vec::new())
            }
            fn reset(&mut self) {
                self.queued.clear();
            }
            fn peek_ready_pts(&self) -> Option<Duration> {
                self.queued.front().map(|p| p.pts)
            }
            fn convert_ready(
                &mut self,
                out: &mut VecDeque<pipeline::DecodedFrame>,
            ) -> pipeline::PipeResult<bool> {
                let Some(p) = self.queued.pop_front() else {
                    return Ok(false);
                };
                let n = p.data[0];
                self.log.lock().unwrap().push(format!("convert {n}"));
                let log = Arc::clone(&self.log);
                let release = move || log.lock().unwrap().push(format!("let go of {n}"));
                out.push_back(DecodedFrame {
                    pts: p.pts,
                    data: FrameData::DmaBuf(Arc::new(crate::frame::DmaBufFrame {
                        width: 1,
                        height: 1,
                        fourcc: 0,
                        modifier: 0,
                        planes: Vec::new(),
                        buffer: n.into(),
                        color_matrix: 0,
                        color_range: 0,
                        is_opaque_fd: false,
                        release: Some(Box::new(release)),
                    })),
                });
                Ok(true)
            }
        }

        let log = Arc::new(Mutex::new(Vec::new()));
        let pipe = Pipeline::new(
            Box::new(FakeDemux::new(4, Duration::from_millis(25))),
            Box::new(PacedDmaBuf {
                queued: VecDeque::new(),
                log: Arc::clone(&log),
            }),
            false,
        );
        let mut s = shown(pipe, "stale-dmabuf");
        // Poll frame 0 and keep it pinned (simulating compositor's live GL texture).
        let _pinned0 = wait_frame(&mut s, Duration::from_secs(2)).expect("frame 0");
        // Do NOT poll frames 1 or 2; keep watching via next_frame_in until frame 2 converts.
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            let _ = s.next_frame_in(Instant::now());
            if log.lock().unwrap().iter().any(|e| e == "convert 2") {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let seen = log.lock().unwrap().clone();
        let let_go_1 = seen.iter().position(|e| e == "let go of 1");
        let convert_2 = seen.iter().position(|e| e == "convert 2");
        assert!(
            let_go_1.is_some() && convert_2.is_some() && let_go_1 < convert_2,
            "unpolled stale DMA-BUF frame 1 must drop before converting frame 2: {seen:?}"
        );
    }
}
