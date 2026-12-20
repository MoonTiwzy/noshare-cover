//! Cover registry: one source per unique (file, speed, loop), no matter how
//! many windows show it.
//!
//! Lifecycle:
//! - global settings change: everything is reset and the epoch is bumped (the
//!   shim drops its textures on a new epoch);
//! - while a cover is shown its file is looked at once per second, no stat() on every
//!   frame (see `look`): a missing file that is there now, or a file replaced on disk, is
//!   opened once it has stopped changing;
//! - failed to open, or a video failed later: one notification, no retries until the file
//!   or the config changes. No notification when the file changed since it was opened (it
//!   is still being written, or was written over in place): it is opened again once it has
//!   stopped changing;
//! - cover not shown for a while: the source is closed (for video this stops
//!   the decode thread) instead of living until the plugin is unloaded.
//!
//! Every `resolve` says how large the cover is drawn. The source gets the largest
//! size asked for lately, so a video shown in a small window is decoded into small
//! frames (see `Want`).
//!
//! Opening never happens on the render path: `resolve` is called from the
//! compositor's render hook, and opening a file (decoding a PNG, reading a GIF,
//! setting up a video decoder and waiting for its first frame) can take tens
//! of milliseconds. A new cover is opened on a loader thread; until it is ready
//! `resolve` returns `None` and the shim keeps drawing the black box, and
//! `next_frame_in` has the shim look again shortly, so it picks the cover up as
//! soon as it lands. Closing doesn't happen there either (see `Retired`).

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, TryRecvError};
use std::time::{Duration, Instant};

use crate::config::{ConfigError, GlUuids, PlayParams, Settings};
use crate::frame::{DRM_FORMAT_NV12, Frame, FrameData};
use crate::media::video::optimize::{
    OptHandle, OptKey, OptResult, OptimizePool, OptimizedMedia, effective_opt_fps, optimize_bucket,
};
use crate::media::{self, Kind, MediaError, Source};
use crate::notify::Notifier;
use crate::worker::Worker;

/// Opens a source for the given parameters (replaced in tests).
pub type Opener = fn(&PlayParams, &Settings) -> Result<Box<dyn Source>, MediaError>;
type OptOpener = fn(&OptimizedMedia, &PlayParams, &Settings) -> Result<Box<dyn Source>, MediaError>;

/// How often the file of a shown cover is looked at (see `Registry::look`).
const LOOK_EVERY: Duration = Duration::from_secs(1);
/// How long an untouched cover waits during active capture before soft-idling its GPU
/// buffers (e.g. off-workspace or occluded window).
const SOFT_IDLE_AFTER: Duration = Duration::from_secs(2);
const EVICT_AFTER: Duration = Duration::from_secs(5);
/// How long the loader keeps polling a freshly opened source for its first
/// frame before handing it over anyway (the render path then just polls it).
const FIRST_FRAME_WAIT: Duration = Duration::from_secs(2);
const FIRST_FRAME_STEP: Duration = Duration::from_millis(4);
/// How soon to look again at a cover that is still being opened.
const OPENING_STEP: Duration = Duration::from_millis(8);
/// How often `next_frame_in` polls while a background optimization transcode is in flight
/// (only caps wait when the cover itself isn't already animating faster, e.g. failed or static).
const OPT_POLL_STEP: Duration = Duration::from_millis(50);
/// Sustained upward tier crossing required before re-transcoding a live cover on resize.
const UPGRADE_RESIZE_DEBOUNCE: Duration = Duration::from_millis(750);
/// Per-frame budget that the first capture frame (`wait_first`) may spend waiting
/// for a cold cover so single-shot screenshots don't see a black box.
const COLD_OPEN_WAIT: Duration = Duration::from_millis(120);
const MAX_PREV_IDS: usize = 16;
const MAX_EVICTED_QUEUE: usize = 256;
const MAX_RULE_CACHE: usize = 32;

/// What tells one version of a file from the next: its modification time and length.
type Stamp = (std::time::SystemTime, u64);

fn stamp_of(path: &std::path::Path) -> Option<Stamp> {
    let meta = std::fs::metadata(path).ok()?;
    Some((meta.modified().ok()?, meta.len()))
}

/// Plain pixels, as opposed to a frame in the decoder's video memory.
fn in_memory(f: &Frame) -> bool {
    matches!(f.data, FrameData::Cpu(_))
}

fn is_cpu_nv12(f: &Frame) -> bool {
    matches!(&f.data, FrameData::Cpu(c) if c.fourcc() == DRM_FORMAT_NV12)
}

fn push_evicted(queue: &mut VecDeque<u64>, ids: impl IntoIterator<Item = u64>) {
    for id in ids {
        if id == 0 {
            continue;
        }
        if queue.len() >= MAX_EVICTED_QUEUE {
            queue.pop_front();
        }
        queue.push_back(id);
    }
}

fn retire_cover_state(
    mut state: State,
    dmabuf_ids: &mut Vec<u64>,
    retired: &mut Retired,
    evicted: &mut VecDeque<u64>,
) {
    if let State::Ready(ref mut src) = state {
        push_evicted(evicted, src.take_evicted_buffers());
    }
    push_evicted(evicted, dmabuf_ids.drain(..));
    retired.state(state);
}

fn normalize_target(size: (u32, u32)) -> (u32, u32) {
    if size.0 > 0 && size.1 > 0 {
        size
    } else {
        (0, 0)
    }
}

fn open_optimized_media(
    media: &OptimizedMedia,
    play: &PlayParams,
    settings: &Settings,
) -> Result<Box<dyn Source>, MediaError> {
    let file = media.open_file().map_err(|e| MediaError::Open {
        path: play.path.display().to_string(),
        reason: e.to_string(),
    })?;
    media::open_video_file(file, play, settings)
}

fn make_opt_key(
    play: &PlayParams,
    stamp: Option<Stamp>,
    target: (u32, u32),
    settings: &Settings,
) -> Option<OptKey> {
    if !settings.optimize || media::kind_for(&play.path) != Some(Kind::Video) {
        return None;
    }
    let stamp = stamp?;
    Some(OptKey {
        path: play.path.clone(),
        stamp,
        bucket: optimize_bucket(target),
        effective_fps: effective_opt_fps(play.max_fps, play.speed),
    })
}

fn bucket_covers(done: (u32, u32), wanted: (u32, u32)) -> bool {
    wanted.0 <= done.0 && wanted.1 <= done.1
}

#[cfg(test)]
trait MockOptHandle: Send {
    fn try_recv(&mut self) -> Option<OptResult>;
    fn cancel(&mut self);
}

#[cfg(test)]
trait MockOptPool: Send {
    fn lookup(&self, key: &OptKey, cache_dir: Option<&Path>) -> Option<OptimizedMedia>;
    fn submit(&self, key: OptKey, cache_dir: Option<PathBuf>) -> Box<dyn MockOptHandle>;
    fn clear_ram_cache(&self);
    fn cancel_all(&self);
    fn is_busy(&self) -> bool;
    fn shutdown(&mut self);
}

enum OptJobInner {
    Real(OptHandle),
    #[cfg(test)]
    Mock(Box<dyn MockOptHandle>),
}

/// Wrapper around `OptHandle` with a 1-slot peek cache so `next_frame_in()` can return
/// `Duration::ZERO` the instant a background optimization finishes on a static monitor
/// without losing the `OptResult` before `poll_upgrade()` runs on the next render frame.
struct OptJob {
    inner: OptJobInner,
    peeked: Option<OptResult>,
}

impl OptJob {
    fn real(h: OptHandle) -> Self {
        Self {
            inner: OptJobInner::Real(h),
            peeked: None,
        }
    }

    #[cfg(test)]
    fn mock(h: Box<dyn MockOptHandle>) -> Self {
        Self {
            inner: OptJobInner::Mock(h),
            peeked: None,
        }
    }

    fn has_result(&mut self) -> bool {
        if self.peeked.is_some() {
            return true;
        }
        self.peeked = match &mut self.inner {
            OptJobInner::Real(h) => h.try_recv(),
            #[cfg(test)]
            OptJobInner::Mock(h) => h.try_recv(),
        };
        self.peeked.is_some()
    }

    fn try_recv(&mut self) -> Option<OptResult> {
        if let Some(res) = self.peeked.take() {
            return Some(res);
        }
        match &mut self.inner {
            OptJobInner::Real(h) => h.try_recv(),
            #[cfg(test)]
            OptJobInner::Mock(h) => h.try_recv(),
        }
    }

    fn cancel(&mut self) {
        self.peeked = None;
        match &mut self.inner {
            OptJobInner::Real(h) => h.cancel(),
            #[cfg(test)]
            OptJobInner::Mock(h) => h.cancel(),
        }
    }
}

enum OptEngine {
    Real(OptimizePool),
    #[cfg(test)]
    Mock(Box<dyn MockOptPool>),
}

impl OptEngine {
    fn lookup(&self, key: &OptKey, cache_dir: Option<&Path>) -> Option<OptimizedMedia> {
        match self {
            Self::Real(p) => p.lookup(key, cache_dir),
            #[cfg(test)]
            Self::Mock(p) => p.lookup(key, cache_dir),
        }
    }

    fn submit(&self, key: OptKey, cache_dir: Option<PathBuf>) -> OptJob {
        match self {
            Self::Real(p) => OptJob::real(p.submit(key, cache_dir)),
            #[cfg(test)]
            Self::Mock(p) => OptJob::mock(p.submit(key, cache_dir)),
        }
    }

    fn clear_ram_cache(&self) {
        match self {
            Self::Real(p) => p.clear_ram_cache(),
            #[cfg(test)]
            Self::Mock(p) => p.clear_ram_cache(),
        }
    }

    fn cancel_all(&self) {
        match self {
            Self::Real(p) => p.cancel_all(),
            #[cfg(test)]
            Self::Mock(p) => p.cancel_all(),
        }
    }

    fn is_busy(&self) -> bool {
        match self {
            Self::Real(p) => p.is_busy(),
            #[cfg(test)]
            Self::Mock(p) => p.is_busy(),
        }
    }

    fn shutdown(&mut self) {
        match self {
            Self::Real(p) => p.shutdown(),
            #[cfg(test)]
            Self::Mock(p) => p.shutdown(),
        }
    }
}

type Loaded = Result<(Box<dyn Source>, Option<Frame>), MediaError>;

/// Opens a source and prepares its first frame on a separate thread.
struct Loader {
    rx: Receiver<Loaded>,
    cancel: Arc<AtomicBool>,
    worker: Option<Worker>,
}

impl Loader {
    fn spawn(
        opener: Opener,
        play: PlayParams,
        settings: Settings,
        initial_target: (u32, u32),
    ) -> Self {
        Self::spawn_with(play.path.display().to_string(), initial_target, move || {
            opener(&play, &settings)
        })
    }

    fn spawn_optimized(
        opt_opener: OptOpener,
        media: OptimizedMedia,
        play: PlayParams,
        settings: Settings,
        initial_target: (u32, u32),
    ) -> Self {
        Self::spawn_with(play.path.display().to_string(), initial_target, move || {
            opt_opener(&media, &play, &settings)
        })
    }

    fn spawn_with<F>(display_path: String, initial_target: (u32, u32), open: F) -> Self
    where
        F: FnOnce() -> Result<Box<dyn Source>, MediaError> + Send + 'static,
    {
        let (tx, rx) = mpsc::sync_channel(1);
        let cancel = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&cancel);
        let job = move || {
            // a panic in a decoder must not take down the compositor
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                load(open, &display_path, initial_target, &stop)
            }))
            .unwrap_or_else(|_| {
                Err(MediaError::Open {
                    path: display_path,
                    reason: "loader crashed".into(),
                })
            });
            let _ = tx.send(r);
        };
        // started from Hyprland's thread: see worker.rs
        let worker = Worker::spawn(c"noshare-open", job).ok();
        Self { rx, cancel, worker }
    }
}

impl Loader {
    /// The thread is done (result sent, or it never started): dropping the
    /// loader now doesn't wait.
    fn finished(&self) -> bool {
        self.worker.as_ref().is_none_or(|w| w.is_finished())
    }

    /// Nobody needs the result any more. Stops the first-frame wait; the open
    /// itself (decoding a whole GIF, setting up a decoder) can't be interrupted,
    /// so the registry parks the loader instead of dropping it on the render path.
    fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

impl Drop for Loader {
    fn drop(&mut self) {
        // The thread must be gone before the plugin can be unloaded. The registry
        // only drops loaders that are finished, or on its own drop (unload).
        self.cancel();
        self.worker.take(); // joins
    }
}

fn load<F>(open: F, display_path: &str, initial_target: (u32, u32), cancel: &AtomicBool) -> Loaded
where
    F: FnOnce() -> Result<Box<dyn Source>, MediaError>,
{
    let cancelled = || MediaError::Open {
        path: display_path.to_owned(),
        reason: "cancelled".into(),
    };
    if cancel.load(Ordering::Relaxed) {
        return Err(cancelled());
    }
    let mut src = open()?;
    // Drop on this loader thread if already cancelled so `Retired` won't spawn a
    // second `noshare-close` thread just to drop it.
    if cancel.load(Ordering::Relaxed) {
        drop(src);
        return Err(cancelled());
    }
    if initial_target.0 > 0 && initial_target.1 > 0 {
        src.set_target(initial_target.0, initial_target.1);
    }
    let deadline = Instant::now() + FIRST_FRAME_WAIT;
    loop {
        if let Some(frame) = src.wait_first_frame(deadline, cancel)? {
            return Ok((src, Some(frame)));
        }
        if cancel.load(Ordering::Relaxed) {
            drop(src);
            return Err(cancelled());
        }
        if Instant::now() >= deadline {
            return Ok((src, None));
        }
        std::thread::sleep(FIRST_FRAME_STEP);
    }
}

enum State {
    /// Being opened on a loader thread. `retry` is set when this is a reopen of
    /// a file that was missing (its absence was already reported). `loaded_target`
    /// is the target size told to the source before its first poll.
    /// `from_optimized` is set when a `0 ms` cache hit opened the optimized media
    /// directly so an unexpected error falls back cleanly to the original path.
    Opening {
        loader: Loader,
        retry: bool,
        loaded_target: (u32, u32),
        from_optimized: bool,
    },
    Ready(Box<dyn Source>),
    Missing,
    /// Open or runtime decode failed. `waiting == true` means the file was changing on
    /// disk (`written_over`), so `next_frame_in` keeps checking once per second until it
    /// settles; `waiting == false` is a permanent failure on an unchanged file (`next_frame_in`
    /// returns `None` so the compositor pump stops polling it, unless a background
    /// optimization upgrade is still running).
    Failed {
        waiting: bool,
    },
}

/// Background optimization + async open running orthogonally to `State` so the original
/// cover plays with zero interruption until Frame 0 of the optimized source is ready.
enum Upgrade {
    Optimizing {
        key: OptKey,
        handle: OptJob,
        target: (u32, u32),
    },
    Loading {
        key: OptKey,
        loader: Loader,
        loaded_target: (u32, u32),
        media: OptimizedMedia,
    },
}

impl Upgrade {
    fn key(&self) -> &OptKey {
        match self {
            Self::Optimizing { key, .. } | Self::Loading { key, .. } => key,
        }
    }
}

fn retire_upgrade(upgrade: Option<Upgrade>, retired: &mut Retired) {
    match upgrade {
        Some(Upgrade::Optimizing { mut handle, .. }) => {
            handle.cancel();
        }
        Some(Upgrade::Loading { loader, .. }) => {
            retired.loader(loader);
        }
        None => {}
    }
}

struct OpenedPlan {
    loader: Loader,
    from_optimized: bool,
    upgrade: Option<Upgrade>,
    opt_done: Option<OptKey>,
    opt_media: Option<OptimizedMedia>,
}

fn plan_open(
    opener: Opener,
    opt_opener: OptOpener,
    opt: Option<&OptEngine>,
    play: &PlayParams,
    settings: Settings,
    stamp: Option<Stamp>,
    initial_target: (u32, u32),
) -> OpenedPlan {
    if let (Some(opt), Some(key)) = (opt, make_opt_key(play, stamp, initial_target, &settings)) {
        if let Some(media) = opt.lookup(&key, settings.optimize_cache_dir.as_deref()) {
            let loader = Loader::spawn_optimized(
                opt_opener,
                media.clone(),
                play.clone(),
                settings,
                initial_target,
            );
            return OpenedPlan {
                loader,
                from_optimized: true,
                upgrade: None,
                opt_done: Some(key),
                opt_media: Some(media),
            };
        }
        let handle = opt.submit(key.clone(), settings.optimize_cache_dir.clone());
        let loader = Loader::spawn(opener, play.clone(), settings, initial_target);
        return OpenedPlan {
            loader,
            from_optimized: false,
            upgrade: Some(Upgrade::Optimizing {
                key,
                handle,
                target: initial_target,
            }),
            opt_done: None,
            opt_media: None,
        };
    }
    OpenedPlan {
        loader: Loader::spawn(opener, play.clone(), settings, initial_target),
        from_optimized: false,
        upgrade: None,
        opt_done: None,
        opt_media: None,
    }
}

/// What goes away with a cover or its source, and can take a while: a loader nobody
/// waits for any more (the open can't be interrupted: decoding a whole GIF, setting up a
/// decoder), a video source (dropping it joins its decode thread, which may be in the
/// middle of a frame), a GIF's frames. Waiting for that in the render hook would stall
/// the compositor, so loaders are parked here and sources are closed on a thread of
/// their own; all of it is reaped once finished, and what is left is joined when the
/// registry itself goes away, on unload.
#[derive(Default)]
struct Retired {
    loaders: Vec<Loader>,
    closing: Vec<Worker>,
}

impl Retired {
    /// What a cover's state holds.
    fn state(&mut self, state: State) {
        match state {
            State::Opening { loader, .. } => self.loader(loader),
            State::Ready(src) => self.source(src),
            State::Missing | State::Failed { .. } => {}
        }
    }

    /// Parked until its thread has finished; what it opened is closed like any source (it
    /// stays in the loader's channel until taken).
    fn loader(&mut self, loader: Loader) {
        loader.cancel();
        if !loader.finished() {
            self.loaders.push(loader);
            return;
        }
        // sent before its thread finished, so it is there if it was sent at all
        if let Ok(Ok((src, _))) = loader.rx.try_recv() {
            self.source(src);
        }
    }

    fn source(&mut self, src: Box<dyn Source>) {
        // a still only has its picture left: nothing to wait for
        if src.kind() == Kind::Still {
            return;
        }
        // started from Hyprland's thread: see worker.rs. A thread that can't be started
        // drops the job, and the source with it, right here.
        if let Ok(w) = Worker::spawn(c"noshare-close", move || drop(src)) {
            self.closing.push(w);
        }
    }

    /// Lets go of what has finished: joining it doesn't wait.
    fn reap(&mut self) {
        for loader in std::mem::take(&mut self.loaders) {
            self.loader(loader);
        }
        self.closing.retain(|w| !w.is_finished());
    }

    fn is_empty(&self) -> bool {
        self.loaders.is_empty() && self.closing.is_empty()
    }
}

/// How large a cover is drawn: the largest size asked for in this stretch of time and
/// the one before it. One cover can be on several monitors and in several windows, each
/// capture frame asking for its own size; with two stretches the answer doesn't flip
/// between them, and it still shrinks a few seconds after the largest window is gone.
#[derive(Default)]
struct Want {
    now: (u32, u32),
    before: (u32, u32),
    since: Option<Instant>,
}

/// Stands for "as large as the source is" inside `Want`.
const FULL: (u32, u32) = (u32::MAX, u32::MAX);

impl Want {
    const STRETCH: Duration = Duration::from_secs(1);

    /// `size` in pixels; a zero side means "at its own size".
    /// A cold `(0, 0)` before any real window size has been seen leaves `now`/`before`
    /// unset (still reporting `(0, 0)`) so the first real window size takes effect
    /// immediately instead of pinning native 4K for `2 * STRETCH`.
    fn add(&mut self, size: (u32, u32), at: Instant) {
        let zero = size.0 == 0 || size.1 == 0;
        if zero && self.now == (0, 0) && self.before == (0, 0) {
            return;
        }
        let size = if zero { FULL } else { size };
        let age = self.since.map(|t| at.saturating_duration_since(t));
        match age {
            Some(a) if a < Self::STRETCH => {}
            Some(a) if a < Self::STRETCH * 2 => {
                self.before = std::mem::take(&mut self.now);
                self.since = Some(at);
            }
            _ => {
                (self.now, self.before) = ((0, 0), (0, 0));
                self.since = Some(at);
            }
        }
        self.now = (self.now.0.max(size.0), self.now.1.max(size.1));
    }

    /// What the source is told: the size in pixels, (0, 0) for its own size.
    fn target(&self) -> (u32, u32) {
        let w = self.now.0.max(self.before.0);
        let h = self.now.1.max(self.before.1);
        if w == u32::MAX || h == u32::MAX {
            (0, 0)
        } else {
            (w, h)
        }
    }
}

struct Cover {
    id: u64,
    state: State,
    /// Orthogonal background optimization and async open of the optimized stream.
    upgrade: Option<Upgrade>,
    /// Key already completed (`Ready`/`NotNeeded`/`Skipped`) or loaded from cache so we do
    /// not re-probe/re-transcode unless the file changes or a larger bucket persists.
    opt_done: Option<OptKey>,
    /// Pins `Arc<OwnedFd>` (or disk path) while the cover is live even if RAM LRU evicts it.
    opt_media: Option<OptimizedMedia>,
    /// Original failure message held while `upgrade` is still attempting to rescue the cover.
    pending_error: Option<String>,
    /// Upward tier crossing waiting `UPGRADE_RESIZE_DEBOUNCE` before launching a new job.
    resize_debounce: Option<((u32, u32), Instant)>,
    current: Option<Frame>,
    polled_in: u64,
    upgrade_polled_in: u64,
    pinned_in: u64,
    pinned_id: u64,
    pinned_gen: u64,
    last_used: Instant,
    soft_idled: bool,
    want: Want,
    /// what the source was last told (see `Want::target`)
    target: (u32, u32),
    /// A source of this cover was opened before: the shim may still hold textures of it
    /// under `id`, so the next one gets a new id (see `resolve`).
    had_source: bool,
    /// Exact earlier ids this cover held before newer sources replaced it. The shim asks
    /// by the id it last drew the cover with, and on another monitor that frame may have
    /// come before one or more new ids (see `next_frame_in`).
    prev_ids: Vec<u64>,
    /// Non-zero DMA-BUF `buffer_id`s emitted by the current source so evicting/replacing
    /// the cover reports them immediately to the shim.
    dmabuf_ids: Vec<u64>,
    /// the file as it was before its source began to be opened (see `written_over`)
    stamp: Option<Stamp>,
    /// a newer file seen at the last look; opened once it is the same at the next one
    /// (a file that is still being written keeps changing)
    changed: Option<Stamp>,
    /// when the file is looked at next
    look_at: Instant,
}

impl Cover {
    fn set_current(&mut self, frame: Frame) {
        #[cfg(target_os = "linux")]
        if let FrameData::DmaBuf(ref d) = frame.data
            && d.buffer != 0
            && !self.dmabuf_ids.contains(&d.buffer)
        {
            const MAX_TRACKED_DMABUFS: usize = 16;
            if self.dmabuf_ids.len() >= MAX_TRACKED_DMABUFS {
                self.dmabuf_ids.remove(0);
            }
            self.dmabuf_ids.push(d.buffer);
        }
        self.current = Some(frame);
    }

    fn look_due(&self, now: Instant) -> bool {
        !matches!(self.state, State::Opening { .. }) && now >= self.look_at
    }

    /// The file at `path` is another one than the source was opened from, or than its open
    /// began with: it may still be being written (a file copied in, an encoder writing
    /// straight to it), and what failed on it is no error of the file's. `look` opens it
    /// again once it stops changing, and that open reports what is wrong with it. A file
    /// that is gone is never looked at again: its error is reported.
    fn written_over(&self, path: &std::path::Path) -> bool {
        stamp_of(path).is_some_and(|seen| Some(seen) != self.stamp)
    }

    /// Its source failed, or failed to open, on a file `written_over`: nothing is reported,
    /// the picture stays if it is plain pixels (one in video memory goes with its source),
    /// and the file is looked at right away. Nothing is open from it now: whatever the
    /// file is next, also the one opened before put back as it was, is opened once it
    /// stops changing.
    fn wait_for_the_file(&mut self, now: Instant) {
        if !self.current.as_ref().is_some_and(in_memory) {
            self.current = None;
        }
        self.stamp = None;
        self.look_at = now;
    }
}

/// What the shim draws: a stable cover id (texture cache key) and the frame.
pub struct CoverView<'a> {
    pub id: u64,
    pub frame: &'a Frame,
}

struct RuleCacheEntry {
    path: Option<String>,
    speed: Option<String>,
    looped: Option<String>,
    fps: Option<String>,
    play: PlayParams,
}

fn effective_settings_from(
    settings: Option<&Settings>,
    nv12_mods: &[u64],
    gl_uuids: Option<&GlUuids>,
) -> Settings {
    let mut s = settings.cloned().unwrap_or_default();
    if s.nv12_mods.is_empty() && !nv12_mods.is_empty() {
        s.nv12_mods = nv12_mods.to_vec();
    }
    if s.gl_uuids.is_none() && gl_uuids.is_some() {
        s.gl_uuids = gl_uuids.cloned();
    }
    s
}

pub struct Registry {
    settings: Option<Settings>,
    nv12_mods: Vec<u64>,
    gl_uuids: Option<GlUuids>,
    /// Cached default `PlayParams` so `resolve_rule` avoids cloning `PathBuf` on every frame.
    default_play: PlayParams,
    /// Bounded cache of `(rule_path, rule_speed, rule_loop) -> PlayParams` cleared on
    /// `set_settings`, eliminating per-frame heap allocations and `getenv("HOME")` on the
    /// render loop for windows with rule overrides.
    rule_cache: Vec<RuleCacheEntry>,
    epoch: u64,
    covers: HashMap<PlayParams, Cover>,
    next_id: u64,
    frame_no: u64,
    /// Frames handed out during the current render frame, pinned until `end_frame()` so
    /// FFI pointers/fds remain valid even if a cover is updated or refused mid-frame.
    frame_pins: Vec<Frame>,
    /// Evicted DMA-BUF `buffer_id`s queued for `take_evicted_buffers`.
    evicted_buffers: VecDeque<u64>,
    wait_first: bool,
    wait_deadline: Option<Instant>,
    notifier: Notifier,
    opener: Opener,
    opt_opener: OptOpener,
    opt: Option<OptEngine>,
    retired: Retired,
}

impl Default for Registry {
    fn default() -> Self {
        let mut reg = Self::with_opener(media::open);
        reg.opt = Some(OptEngine::Real(OptimizePool::new()));
        reg
    }
}

impl Drop for Registry {
    fn drop(&mut self) {
        if let Some(opt) = self.opt.as_ref() {
            opt.cancel_all();
        }
        for cover in self.covers.values_mut() {
            if let State::Opening { loader, .. } = &cover.state {
                loader.cancel();
            }
            match &mut cover.upgrade {
                Some(Upgrade::Optimizing { handle, .. }) => handle.cancel(),
                Some(Upgrade::Loading { loader, .. }) => loader.cancel(),
                None => {}
            }
        }
        self.frame_pins.clear();
        self.covers.clear();
        if let Some(opt) = self.opt.as_mut() {
            opt.shutdown();
        }
        self.retired = Retired::default();
    }
}

impl Registry {
    pub fn with_opener(opener: Opener) -> Self {
        Self {
            settings: None,
            nv12_mods: Vec::new(),
            gl_uuids: None,
            default_play: Settings::default().default_play(),
            rule_cache: Vec::new(),
            epoch: 0,
            covers: HashMap::new(),
            next_id: 1,
            frame_no: 0,
            frame_pins: Vec::new(),
            evicted_buffers: VecDeque::new(),
            wait_first: false,
            wait_deadline: None,
            notifier: Notifier::default(),
            opener,
            opt_opener: open_optimized_media,
            opt: None,
            retired: Retired::default(),
        }
    }

    #[cfg(test)]
    fn with_test_optimizer(
        opener: Opener,
        opt_opener: OptOpener,
        opt: Box<dyn MockOptPool>,
    ) -> Self {
        let mut reg = Self::with_opener(opener);
        reg.opt_opener = opt_opener;
        reg.opt = Some(OptEngine::Mock(opt));
        reg
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    fn effective_settings(&self) -> Settings {
        effective_settings_from(
            self.settings.as_ref(),
            &self.nv12_mods,
            self.gl_uuids.as_ref(),
        )
    }

    pub fn settings(&self) -> Settings {
        self.effective_settings()
    }

    /// The default cover's parameters (no window rules applied).
    pub fn default_play(&self) -> PlayParams {
        self.default_play.clone()
    }

    pub fn notifier(&mut self) -> &mut Notifier {
        &mut self.notifier
    }

    /// Record DRM format modifiers supported by the compositor for 2-plane NV12 (`R8` +
    /// `GR88`) DMA-BUF import. Preserved across subsequent `set_settings` calls.
    pub fn set_nv12_modifiers(&mut self, mods: Vec<u64>) {
        if self.nv12_mods == mods {
            return;
        }
        self.nv12_mods = mods.clone();
        if let Some(s) = self.settings.as_mut() {
            s.nv12_mods = mods;
        }
    }

    /// Record OpenGL context driver and device UUIDs for Vulkan-to-GL `OPAQUE_FD` NV12
    /// interop. Preserved across subsequent `set_settings` calls.
    pub fn set_gl_uuids(&mut self, driver: [u8; 16], devices: Vec<[u8; 16]>) {
        let next = Some(GlUuids { driver, devices });
        if self.gl_uuids == next {
            return;
        }
        self.gl_uuids = next.clone();
        if let Some(s) = self.settings.as_mut() {
            s.gl_uuids = next;
        }
    }

    /// New global settings. If they changed, reset everything without opening any files:
    /// covers are opened lazily on the first capture frame.
    pub fn set_settings(&mut self, mut settings: Settings, error: Option<ConfigError>) {
        if settings.nv12_mods.is_empty() && !self.nv12_mods.is_empty() {
            settings.nv12_mods = self.nv12_mods.clone();
        }
        if settings.gl_uuids.is_none() && self.gl_uuids.is_some() {
            settings.gl_uuids = self.gl_uuids.clone();
        }
        if self.settings.as_ref() == Some(&settings) {
            return;
        }
        let opt_changed = self.settings.as_ref().is_some_and(|prev| {
            prev.optimize != settings.optimize
                || prev.optimize_cache_dir != settings.optimize_cache_dir
        });
        // sources are closed and loaders parked off the render path (see `Retired`)
        for (_, mut cover) in std::mem::take(&mut self.covers) {
            retire_upgrade(cover.upgrade, &mut self.retired);
            retire_cover_state(
                cover.state,
                &mut cover.dmabuf_ids,
                &mut self.retired,
                &mut self.evicted_buffers,
            );
        }
        if opt_changed && let Some(opt) = self.opt.as_ref() {
            opt.cancel_all();
            opt.clear_ram_cache();
        }
        self.rule_cache.clear();
        self.default_play = settings.default_play();
        self.settings = Some(settings);
        self.epoch += 1;
        self.notifier.reset();
        if let Some(e) = error {
            self.notifier.push(e.to_string());
        }
    }

    pub fn begin_frame(&mut self) {
        self.frame_pins.clear();
        self.frame_no += 1;
        self.retired.reap();
    }

    /// Allow `resolve` in this frame to wait briefly for a cold cover's first frame
    /// (first frame of a capture / single-shot screenshot). Cleared by `end_frame`.
    pub fn set_wait_first(&mut self, wait: bool) {
        self.wait_first = wait;
        if !wait {
            self.wait_deadline = None;
        }
    }

    /// Resolve a window's cover directly from optional rule overrides, borrowing
    /// `default_play` (or a cached rule `PlayParams`) with zero per-frame heap allocations.
    /// Returns `Ok(view)` when a frame is ready, or `Err(cover_id)` otherwise.
    pub fn resolve_rule(
        &mut self,
        rule_path: Option<&str>,
        rule_speed: Option<&str>,
        rule_loop: Option<&str>,
        rule_fps: Option<&str>,
        size: (u32, u32),
        now: Instant,
    ) -> Result<CoverView<'_>, u64> {
        fn norm(v: Option<&str>) -> Option<&str> {
            v.map(str::trim).filter(|s| !s.is_empty())
        }
        let rule_path = norm(rule_path);
        let rule_speed = norm(rule_speed);
        let rule_loop = norm(rule_loop);
        let rule_fps = norm(rule_fps);
        if rule_path.is_none() && rule_speed.is_none() && rule_loop.is_none() && rule_fps.is_none()
        {
            return self.resolve_default(size, now);
        }
        let idx = if let Some(pos) = self.rule_cache.iter().position(|e| {
            e.path.as_deref() == rule_path
                && e.speed.as_deref() == rule_speed
                && e.looped.as_deref() == rule_loop
                && e.fps.as_deref() == rule_fps
        }) {
            pos
        } else {
            let (play, warn) = self
                .default_play
                .clone()
                .with_rule_full(rule_path, rule_speed, rule_loop, rule_fps);
            if let Some(msg) = warn {
                self.notifier.push(msg);
            }
            if self.rule_cache.len() >= MAX_RULE_CACHE {
                self.rule_cache.remove(0);
            }
            self.rule_cache.push(RuleCacheEntry {
                path: rule_path.map(str::to_owned),
                speed: rule_speed.map(str::to_owned),
                looped: rule_loop.map(str::to_owned),
                fps: rule_fps.map(str::to_owned),
                play,
            });
            self.rule_cache.len() - 1
        };
        if self.rule_cache[idx].play.path.as_os_str().is_empty() {
            return Err(0);
        }
        if !self.covers.contains_key(&self.rule_cache[idx].play) {
            let play = self.rule_cache[idx].play.clone();
            self.start(&play, size, now);
        }
        if self
            .covers
            .get(&self.rule_cache[idx].play)
            .is_some_and(|c| c.look_due(now))
        {
            let play = self.rule_cache[idx].play.clone();
            self.look(&play, now);
        }
        finish_resolve(
            &mut self.covers,
            &mut self.retired,
            &mut self.notifier,
            &mut self.next_id,
            &mut self.frame_pins,
            &mut self.evicted_buffers,
            self.opener,
            self.opt_opener,
            self.opt.as_ref(),
            self.settings.as_ref(),
            &self.nv12_mods,
            self.gl_uuids.as_ref(),
            self.frame_no,
            self.wait_first,
            &mut self.wait_deadline,
            &self.rule_cache[idx].play,
            size,
            now,
        )
    }

    /// Cover for a window. `None` means nothing to draw (no file, error, no frame yet).
    /// `size`: how large it is drawn, in pixels; a zero side means at its own size.
    pub fn resolve(
        &mut self,
        play: &PlayParams,
        size: (u32, u32),
        now: Instant,
    ) -> Option<CoverView<'_>> {
        self.resolve_entry(play, size, now).ok()
    }

    fn resolve_default(&mut self, size: (u32, u32), now: Instant) -> Result<CoverView<'_>, u64> {
        if self.default_play.path.as_os_str().is_empty() {
            return Err(0);
        }
        if !self.covers.contains_key(&self.default_play) {
            let play = self.default_play.clone();
            self.start(&play, size, now);
        }
        if self
            .covers
            .get(&self.default_play)
            .is_some_and(|c| c.look_due(now))
        {
            let play = self.default_play.clone();
            self.look(&play, now);
        }
        finish_resolve(
            &mut self.covers,
            &mut self.retired,
            &mut self.notifier,
            &mut self.next_id,
            &mut self.frame_pins,
            &mut self.evicted_buffers,
            self.opener,
            self.opt_opener,
            self.opt.as_ref(),
            self.settings.as_ref(),
            &self.nv12_mods,
            self.gl_uuids.as_ref(),
            self.frame_no,
            self.wait_first,
            &mut self.wait_deadline,
            &self.default_play,
            size,
            now,
        )
    }

    fn resolve_entry(
        &mut self,
        play: &PlayParams,
        size: (u32, u32),
        now: Instant,
    ) -> Result<CoverView<'_>, u64> {
        // no default cover and no rule for this window: nothing to draw, not an error
        if play.path.as_os_str().is_empty() {
            return Err(0);
        }
        if !self.covers.contains_key(play) {
            self.start(play, size, now);
        }
        self.look(play, now);
        finish_resolve(
            &mut self.covers,
            &mut self.retired,
            &mut self.notifier,
            &mut self.next_id,
            &mut self.frame_pins,
            &mut self.evicted_buffers,
            self.opener,
            self.opt_opener,
            self.opt.as_ref(),
            self.settings.as_ref(),
            &self.nv12_mods,
            self.gl_uuids.as_ref(),
            self.frame_no,
            self.wait_first,
            &mut self.wait_deadline,
            play,
            size,
            now,
        )
    }

    /// Looks at the file of a shown cover, at most once per `LOOK_EVERY`: from a capture
    /// frame (`resolve`), and on a still screen, where none comes, from the shim's question
    /// when the cover changes next (`next_frame_in`). A missing file that is there now, and
    /// a file replaced on disk, are opened once they are the same at two looks in a row: one
    /// that is still being copied or written would fail to open, and that would be reported.
    /// A replaced file is also opened again after its source failed: an open may have read
    /// a file that was only half there, and a video breaks on a file written over in place
    /// (if the file changed since, that wasn't reported, see `Cover::written_over`). The
    /// cover keeps its id and its picture until the new source is there (see `resolve`).
    fn look(&mut self, play: &PlayParams, now: Instant) {
        let Some(cover) = self.covers.get_mut(play) else {
            return;
        };
        if !cover.look_due(now) {
            return;
        }
        cover.look_at = now + LOOK_EVERY;
        let (retry, seen) = if matches!(cover.state, State::Missing) {
            let seen = stamp_of(&play.path);
            if seen.is_none() || seen != cover.changed {
                cover.changed = seen;
                return;
            }
            (cover.changed, cover.stamp) = (None, seen);
            (true, seen)
        } else {
            let seen = stamp_of(&play.path);
            if seen.is_none() || seen == cover.stamp {
                cover.changed = None;
                return;
            }
            if seen != cover.changed {
                cover.changed = seen;
                return;
            }
            (cover.changed, cover.stamp) = (None, seen);
            // the old picture stays up until the new one is there, if it is plain pixels
            if !cover.current.as_ref().is_some_and(in_memory) {
                cover.current = None;
            }
            cover.target = (0, 0);
            (false, seen)
        };
        let initial_target = normalize_target(cover.want.target());
        let open_settings = self.effective_settings();
        let plan = plan_open(
            self.opener,
            self.opt_opener,
            self.opt.as_ref(),
            play,
            open_settings,
            seen,
            initial_target,
        );
        if let Some(cover) = self.covers.get_mut(play) {
            retire_upgrade(cover.upgrade.take(), &mut self.retired);
            cover.upgrade = plan.upgrade;
            cover.opt_done = plan.opt_done;
            cover.opt_media = plan.opt_media;
            cover.pending_error = None;
            cover.resize_debounce = None;
            let old = std::mem::replace(
                &mut cover.state,
                State::Opening {
                    loader: plan.loader,
                    retry,
                    loaded_target: initial_target,
                    from_optimized: plan.from_optimized,
                },
            );
            retire_cover_state(
                old,
                &mut cover.dmabuf_ids,
                &mut self.retired,
                &mut self.evicted_buffers,
            );
        }
    }

    /// Start opening a cover ahead of time: a window just got a rule with it,
    /// so by the first capture (a single screenshot has no second frame to
    /// catch up in) the frame is already there. No-op if the cover exists.
    pub fn warm(&mut self, play: &PlayParams, now: Instant) {
        self.warm_sized(play, (0, 0), now);
    }

    /// Like [`Self::warm`], hinting the pixel size the cover will be drawn at so
    /// oversized still/GIF/video covers open at display size right away.
    pub fn warm_sized(&mut self, play: &PlayParams, size: (u32, u32), now: Instant) {
        if play.path.as_os_str().is_empty() || self.covers.contains_key(play) {
            return;
        }
        self.start(play, size, now);
    }

    fn start(&mut self, play: &PlayParams, size: (u32, u32), now: Instant) {
        let id = self.next_id;
        self.next_id += 1;
        let settings = self.effective_settings();
        // the file as it is before the loader thread can read it (see `Cover::written_over`)
        let stamp = stamp_of(&play.path);
        let initial_target = normalize_target(size);
        let plan = plan_open(
            self.opener,
            self.opt_opener,
            self.opt.as_ref(),
            play,
            settings,
            stamp,
            initial_target,
        );
        let state = State::Opening {
            loader: plan.loader,
            retry: false,
            loaded_target: initial_target,
            from_optimized: plan.from_optimized,
        };
        self.covers.insert(
            play.clone(),
            Cover {
                id,
                state,
                upgrade: plan.upgrade,
                opt_done: plan.opt_done,
                opt_media: plan.opt_media,
                pending_error: None,
                resize_debounce: None,
                current: None,
                polled_in: 0,
                upgrade_polled_in: 0,
                pinned_in: 0,
                pinned_id: 0,
                pinned_gen: 0,
                last_used: now,
                soft_idled: false,
                want: Want::default(),
                target: (0, 0),
                had_source: false,
                prev_ids: Vec::new(),
                dmabuf_ids: Vec::new(),
                stamp,
                changed: None,
                look_at: now + LOOK_EVERY,
            },
        );
    }

    /// The id of the cover with these parameters, also while it has no frame yet.
    #[cfg(test)]
    pub fn id_of(&self, play: &PlayParams) -> Option<u64> {
        self.covers.get(play).map(|c| c.id)
    }

    /// The shim couldn't make a texture of cover `id`'s frame, which came in video
    /// memory: drop it and have the source hand out pixels from now on.
    pub fn refuse_video_memory(&mut self, id: u64) {
        let Some(cover) = self.covers.values_mut().find(|c| c.id == id) else {
            return;
        };
        if let State::Ready(src) = &mut cover.state {
            src.refuse_video_memory();
        }
        if !cover.current.as_ref().is_some_and(in_memory) {
            cover.current = None;
        }
    }

    /// The shim couldn't draw a CPU NV12 frame for cover `id` (e.g. HDR target or
    /// unsupported GLES3 shader path): drop it and have the source emit packed BGRA/XRGB.
    pub fn refuse_cpu_nv12(&mut self, id: u64) {
        let Some(cover) = self.covers.values_mut().find(|c| c.id == id) else {
            return;
        };
        if let State::Ready(src) = &mut cover.state {
            src.refuse_cpu_nv12();
        }
        if cover.current.as_ref().is_some_and(is_cpu_nv12) {
            cover.current = None;
        }
    }

    /// Drain DMA-BUF `buffer_id`s whose backing buffers have been destroyed or trimmed
    /// (from live sources and evicted/replaced covers) into `out`.
    pub fn take_evicted_buffers(&mut self, out: &mut [u64]) -> usize {
        for cover in self.covers.values_mut() {
            if let State::Ready(src) = &mut cover.state {
                push_evicted(&mut self.evicted_buffers, src.take_evicted_buffers());
            }
        }
        let mut written = 0;
        for slot in out.iter_mut() {
            let Some(id) = self.evicted_buffers.pop_front() else {
                break;
            };
            *slot = id;
            written += 1;
        }
        written
    }

    /// When cover `id` will have something new to show: zero if it has it now. The shim
    /// asks this about every cover on a captured monitor and repaints by it instead of at
    /// a fixed rate. A cover whose picture doesn't change by itself (a still, a video that
    /// ended, a missing or broken file) is due when its file is looked at next: on a still
    /// screen this question is what looks at it, and only a new picture makes it zero.
    /// Asked by an id the cover had before its newer sources, it is zero at once: that box
    /// is on a monitor not drawn since then, so it shows an earlier picture, and its repaint
    /// draws the current one under the current id. `None`: no such cover.
    pub fn next_frame_in(&mut self, id: u64, now: Instant) -> Option<Duration> {
        let asked = |c: &Cover| c.id == id || c.prev_ids.contains(&id);
        let (play, cover) = self.covers.iter().find(|(_, c)| asked(c))?;
        if cover.look_due(now) {
            let play = play.clone();
            self.look(&play, now); // keeps the id (see `resolve`)
        }
        let cover = self.covers.values_mut().find(|c| asked(c))?;
        // the shim asks about what is on a captured monitor: shown, on a still one too
        cover.last_used = now;
        cover.soft_idled = false;
        if cover.id != id {
            return Some(Duration::ZERO);
        }
        let look = cover.look_at.saturating_duration_since(now);
        let upgrade_wait = match &mut cover.upgrade {
            Some(Upgrade::Optimizing { handle, .. }) => Some(if handle.has_result() {
                Duration::ZERO
            } else {
                OPT_POLL_STEP
            }),
            Some(Upgrade::Loading { loader, .. }) => Some(if loader.finished() {
                Duration::ZERO
            } else {
                OPENING_STEP
            }),
            None => None,
        };
        let debounce_wait = cover
            .resize_debounce
            .map(|(_, since)| (since + UPGRADE_RESIZE_DEBOUNCE).saturating_duration_since(now));
        let base = match &mut cover.state {
            // picked up by the next resolve; until then look again shortly
            State::Opening { loader, .. } => Some(if loader.finished() {
                Duration::ZERO
            } else {
                OPENING_STEP
            }),
            State::Ready(src) => Some(src.next_frame_in(now).map_or(look, |next| next.min(look))),
            State::Missing | State::Failed { waiting: true } => Some(look),
            // Permanent open/decode failure on an unchanged file: tell the pump to stop
            // polling so failed covers never spin Hyprland's render loop (unless a
            // background optimization upgrade is still attempting to rescue the cover).
            State::Failed { waiting: false } => None,
        };
        let mut best = base;
        if let Some(u) = upgrade_wait {
            best = Some(best.map_or(u, |b| b.min(u)));
        }
        if let Some(d) = debounce_wait
            && matches!(cover.state, State::Ready(_))
        {
            best = Some(best.map_or(d, |b| b.min(d)));
        }
        best
    }

    /// End of frame: release frame pins, reset first-frame wait, soft-idle off-workspace
    /// covers untouched for >2s, and close covers nobody has shown for >5s.
    pub fn end_frame(&mut self, now: Instant) {
        self.frame_pins.clear();
        self.wait_first = false;
        self.wait_deadline = None;
        self.evict_stale(now);
    }

    fn evict_stale(&mut self, now: Instant) {
        let mut stale = Vec::new();
        for (play, cover) in &mut self.covers {
            let age = now.saturating_duration_since(cover.last_used);
            if age >= EVICT_AFTER {
                stale.push(play.clone());
            } else if play.looped && !cover.soft_idled && age >= SOFT_IDLE_AFTER {
                // Only soft-idle looped covers: a non-looped cover whose video already
                // ended only has its final frame in `cover.current` (its worker exited),
                // so clearing it here would turn the cover permanently black if shown
                // again before `EVICT_AFTER`. Non-looped sources already drop/self-idle
                // on their own and still evict at `EVICT_AFTER`.
                // Drop held DMA-BUF frame first so its release callback runs before
                // `idle(true)` trims the decoder's output ring.
                if !cover.current.as_ref().is_some_and(in_memory) {
                    cover.current = None;
                }
                if let State::Ready(src) = &mut cover.state {
                    src.idle(true);
                    push_evicted(&mut self.evicted_buffers, src.take_evicted_buffers());
                }
                cover.soft_idled = true;
            }
        }
        for play in stale {
            if let Some(mut cover) = self.covers.remove(&play) {
                retire_upgrade(cover.upgrade, &mut self.retired);
                retire_cover_state(
                    cover.state,
                    &mut cover.dmabuf_ids,
                    &mut self.retired,
                    &mut self.evicted_buffers,
                );
            }
        }
    }

    /// Reap finished background workers and evict stale covers (or all covers when `force`
    /// is true, e.g. once screen capture has ended). Returns `true` while any covers or
    /// background load/close/optimize workers still remain.
    pub fn gc(&mut self, force: bool, now: Instant) -> bool {
        if force {
            self.frame_pins.clear();
            if !self.covers.is_empty() {
                for (_, mut cover) in std::mem::take(&mut self.covers) {
                    retire_upgrade(cover.upgrade, &mut self.retired);
                    retire_cover_state(
                        cover.state,
                        &mut cover.dmabuf_ids,
                        &mut self.retired,
                        &mut self.evicted_buffers,
                    );
                }
                self.epoch += 1;
            }
            if let Some(opt) = self.opt.as_ref() {
                opt.cancel_all();
                opt.clear_ram_cache();
            }
        } else {
            self.evict_stale(now);
        }
        self.retired.reap();
        !self.covers.is_empty()
            || !self.retired.is_empty()
            || self.opt.as_ref().is_some_and(OptEngine::is_busy)
    }

    /// Live cover ids (the shim frees textures for ids not listed here).
    pub fn live_ids(&self) -> impl Iterator<Item = u64> + '_ {
        self.covers.values().map(|c| c.id)
    }

    pub fn len(&self) -> usize {
        self.covers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.covers.is_empty()
    }
}

#[allow(clippy::too_many_arguments)]
fn poll_upgrade(
    cover: &mut Cover,
    play: &PlayParams,
    frame_no: u64,
    opt_opener: OptOpener,
    settings: Option<&Settings>,
    nv12_mods: &[u64],
    gl_uuids: Option<&GlUuids>,
    next_id: &mut u64,
    retired: &mut Retired,
    notifier: &mut Notifier,
    evicted_buffers: &mut VecDeque<u64>,
) {
    let flush_pending_if_failed = |cover: &mut Cover, notifier: &mut Notifier| {
        if matches!(cover.state, State::Failed { waiting: false })
            && let Some(msg) = cover.pending_error.take()
        {
            notifier.push(msg);
        }
    };

    match cover.upgrade.as_mut() {
        Some(Upgrade::Optimizing { handle, .. }) => {
            let Some(result) = handle.try_recv() else {
                return;
            };
            let Some(Upgrade::Optimizing { key, target, .. }) = cover.upgrade.take() else {
                return;
            };
            match result {
                OptResult::Ready(media) => {
                    if cover.stamp != Some(key.stamp) || stamp_of(&play.path) != Some(key.stamp) {
                        return;
                    }
                    let load_target = match normalize_target(cover.want.target()) {
                        (0, 0) => target,
                        t => t,
                    };
                    let open_settings = effective_settings_from(settings, nv12_mods, gl_uuids);
                    let loader = Loader::spawn_optimized(
                        opt_opener,
                        media.clone(),
                        play.clone(),
                        open_settings,
                        load_target,
                    );
                    cover.upgrade = Some(Upgrade::Loading {
                        key,
                        loader,
                        loaded_target: load_target,
                        media,
                    });
                }
                OptResult::NotNeeded | OptResult::Skipped => {
                    cover.opt_done = Some(key);
                    flush_pending_if_failed(cover, notifier);
                }
            }
        }
        Some(Upgrade::Loading { loader, .. }) => {
            let received = match loader.rx.try_recv() {
                Err(TryRecvError::Empty) => return,
                Ok(res) => Some(res),
                Err(TryRecvError::Disconnected) => None,
            };
            let Some(Upgrade::Loading {
                key,
                loader,
                loaded_target,
                media,
            }) = cover.upgrade.take()
            else {
                return;
            };
            retired.loader(loader);
            match received {
                Some(Ok((mut new_src, Some(first_frame)))) => {
                    if cover.stamp != Some(key.stamp) || stamp_of(&play.path) != Some(key.stamp) {
                        retired.source(new_src);
                        return;
                    }
                    new_src.shown();
                    cover.target = loaded_target;
                    cover.pending_error = None;
                    if cover.had_source {
                        if cover.prev_ids.len() >= MAX_PREV_IDS {
                            cover.prev_ids.remove(0);
                        }
                        cover.prev_ids.push(cover.id);
                        cover.id = *next_id;
                        *next_id += 1;
                    }
                    cover.had_source = true;
                    cover.opt_done = Some(key);
                    cover.opt_media = Some(media);
                    // Retire old state (and drain its tracked DMA-BUF ids) before recording
                    // `first_frame` so the new source's DMA-BUF buffer id is never evicted.
                    let old = std::mem::replace(&mut cover.state, State::Ready(new_src));
                    retire_cover_state(old, &mut cover.dmabuf_ids, retired, evicted_buffers);
                    cover.set_current(first_frame);
                    cover.polled_in = frame_no;
                }
                Some(Ok((new_src, None))) => {
                    retired.source(new_src);
                    cover.opt_done = Some(key);
                    flush_pending_if_failed(cover, notifier);
                }
                Some(Err(_)) | None => {
                    cover.opt_done = Some(key);
                    flush_pending_if_failed(cover, notifier);
                }
            }
        }
        None => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn check_resize_upgrade(
    cover: &mut Cover,
    play: &PlayParams,
    now: Instant,
    opt: Option<&OptEngine>,
    opt_opener: OptOpener,
    settings: Option<&Settings>,
    nv12_mods: &[u64],
    gl_uuids: Option<&GlUuids>,
    retired: &mut Retired,
) {
    let Some(opt) = opt else {
        return;
    };
    if !settings.is_none_or(|s| s.optimize)
        || media::kind_for(&play.path) != Some(Kind::Video)
        || matches!(
            cover.state,
            State::Missing | State::Failed { waiting: true }
        )
    {
        cover.resize_debounce = None;
        return;
    }
    let Some(stamp) = cover.stamp else {
        cover.resize_debounce = None;
        return;
    };
    let want_target = normalize_target(cover.want.target());
    if want_target == (0, 0) {
        return;
    }
    let wanted_bucket = optimize_bucket(want_target);
    let effective_fps = effective_opt_fps(play.max_fps, play.speed);
    let covered = cover
        .upgrade
        .as_ref()
        .map(Upgrade::key)
        .or(cover.opt_done.as_ref())
        .is_some_and(|k| {
            k.stamp == stamp
                && k.effective_fps == effective_fps
                && bucket_covers(k.bucket, wanted_bucket)
        });
    if covered {
        cover.resize_debounce = None;
        return;
    }
    match cover.resize_debounce {
        Some((deb_bucket, since)) if deb_bucket == wanted_bucket => {
            if now.saturating_duration_since(since) < UPGRADE_RESIZE_DEBOUNCE {
                return;
            }
            cover.resize_debounce = None;
            let new_key = OptKey {
                path: play.path.clone(),
                stamp,
                bucket: wanted_bucket,
                effective_fps,
            };
            retire_upgrade(cover.upgrade.take(), retired);
            let cache_dir = settings.and_then(|s| s.optimize_cache_dir.as_deref());
            if let Some(media) = opt.lookup(&new_key, cache_dir) {
                let open_settings = effective_settings_from(settings, nv12_mods, gl_uuids);
                let loader = Loader::spawn_optimized(
                    opt_opener,
                    media.clone(),
                    play.clone(),
                    open_settings,
                    want_target,
                );
                cover.upgrade = Some(Upgrade::Loading {
                    key: new_key,
                    loader,
                    loaded_target: want_target,
                    media,
                });
            } else {
                let handle = opt.submit(new_key.clone(), cache_dir.map(Path::to_path_buf));
                cover.upgrade = Some(Upgrade::Optimizing {
                    key: new_key,
                    handle,
                    target: want_target,
                });
            }
        }
        _ => {
            cover.resize_debounce = Some((wanted_bucket, now));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_resolve<'a>(
    covers: &'a mut HashMap<PlayParams, Cover>,
    retired: &mut Retired,
    notifier: &mut Notifier,
    next_id: &mut u64,
    frame_pins: &mut Vec<Frame>,
    evicted_buffers: &mut VecDeque<u64>,
    opener: Opener,
    opt_opener: OptOpener,
    opt: Option<&OptEngine>,
    settings: Option<&Settings>,
    nv12_mods: &[u64],
    gl_uuids: Option<&GlUuids>,
    frame_no: u64,
    wait_first: bool,
    wait_deadline: &mut Option<Instant>,
    play: &PlayParams,
    size: (u32, u32),
    now: Instant,
) -> Result<CoverView<'a>, u64> {
    let Some(cover) = covers.get_mut(play) else {
        return Err(0);
    };
    cover.last_used = now;
    cover.soft_idled = false;
    cover.want.add(size, now);

    if let State::Opening {
        loader,
        retry,
        loaded_target,
        from_optimized,
    } = &cover.state
    {
        let (retry, loaded_target, from_optimized) = (*retry, *loaded_target, *from_optimized);
        let received = if wait_first {
            let deadline = *wait_deadline.get_or_insert_with(|| Instant::now() + COLD_OPEN_WAIT);
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                loader.rx.try_recv().map_err(|e| match e {
                    TryRecvError::Empty => RecvTimeoutError::Timeout,
                    TryRecvError::Disconnected => RecvTimeoutError::Disconnected,
                })
            } else {
                loader.rx.recv_timeout(left)
            }
        } else {
            loader.rx.try_recv().map_err(|e| match e {
                TryRecvError::Empty => RecvTimeoutError::Timeout,
                TryRecvError::Disconnected => RecvTimeoutError::Disconnected,
            })
        };
        let next = match received {
            Err(RecvTimeoutError::Timeout) => None,
            Ok(Ok((mut src, frame))) => {
                // first time on screen: restart its timeline and poll it
                // right below, so the clock starts with this frame
                src.shown();
                cover.target = loaded_target;
                cover.pending_error = None;
                // The shim keeps textures by id and frame generation, and a new source
                // counts its generations (and its video memory buffers) from the start:
                // after an earlier one it gets a new id. The id changes only here, with
                // the picture: the shim asks about the cover by the id it last drew.
                if cover.had_source {
                    if cover.prev_ids.len() >= MAX_PREV_IDS {
                        cover.prev_ids.remove(0);
                    }
                    cover.prev_ids.push(cover.id);
                    cover.id = *next_id;
                    *next_id += 1;
                    // the earlier picture, until the first frame is there, under a
                    // generation no source hands out
                    if let Some(f) = &mut cover.current {
                        f.generation = 0;
                    }
                }
                cover.had_source = true;
                if let Some(f) = frame {
                    cover.set_current(f);
                }
                Some(State::Ready(src))
            }
            // A 0 ms cache hit opened an optimized file that disappeared or became
            // unreadable: fall back seamlessly to the original path without notifying.
            Ok(Err(_)) if from_optimized => {
                cover.opt_media = None;
                let open_settings = effective_settings_from(settings, nv12_mods, gl_uuids);
                let loader = Loader::spawn(opener, play.clone(), open_settings, loaded_target);
                Some(State::Opening {
                    loader,
                    retry,
                    loaded_target,
                    from_optimized: false,
                })
            }
            Ok(Err(MediaError::Missing(p))) => {
                retire_upgrade(cover.upgrade.take(), retired);
                cover.resize_debounce = None;
                cover.pending_error = None;
                if !retry {
                    notifier.push(format!("noshare-cover: file not found: {p}"));
                }
                cover.look_at = now + LOOK_EVERY;
                cover.changed = None; // see `look`
                Some(State::Missing)
            }
            // Opened while it was still being written: a cover is opened at once when
            // it is first asked for, and a file may change again while it is opened.
            Ok(Err(_)) if cover.written_over(&play.path) => {
                retire_upgrade(cover.upgrade.take(), retired);
                cover.resize_debounce = None;
                cover.pending_error = None;
                cover.wait_for_the_file(now);
                Some(State::Failed { waiting: true })
            }
            Ok(Err(e)) => {
                let msg = format!("noshare-cover: {e}");
                if cover.upgrade.is_some() {
                    cover.pending_error = Some(msg);
                } else {
                    notifier.push(msg);
                }
                cover.current = None; // of the file's earlier version
                cover.look_at = now + LOOK_EVERY;
                Some(State::Failed { waiting: false })
            }
            Err(RecvTimeoutError::Disconnected) => {
                let msg = String::from("noshare-cover: failed to start the cover loader");
                if cover.upgrade.is_some() {
                    cover.pending_error = Some(msg);
                } else {
                    notifier.push(msg);
                }
                cover.current = None;
                cover.look_at = now + LOOK_EVERY;
                Some(State::Failed { waiting: false })
            }
        };
        if let Some(state) = next {
            // Retire the finished Loader rather than dropping it inline so the render
            // thread never blocks in pthread_join while `noshare-open` unwinds its stack.
            let old = std::mem::replace(&mut cover.state, state);
            retired.state(old);
        }
    }

    if cover.upgrade_polled_in != frame_no {
        cover.upgrade_polled_in = frame_no;
        poll_upgrade(
            cover,
            play,
            frame_no,
            opt_opener,
            settings,
            nv12_mods,
            gl_uuids,
            next_id,
            retired,
            notifier,
            evicted_buffers,
        );
    }

    let mut reopen_target = None;
    if let State::Ready(src) = &mut cover.state {
        let target = cover.want.target();
        if target != cover.target {
            cover.target = target;
            src.set_target(target.0, target.1);
            if src.needs_reopen() {
                reopen_target = Some(target);
            }
        }
    }
    if let Some(target) = reopen_target
        && let Some(seen) = stamp_of(&play.path)
    {
        // Reopen asynchronously at higher resolution while keeping the current CPU frame
        // visible (zero render-thread disk I/O, zero black flash). If the file was deleted
        // since opening (`stamp_of` is `None`), keep showing the existing lower-res frame.
        retire_upgrade(cover.upgrade.take(), retired);
        cover.resize_debounce = None;
        cover.stamp = Some(seen);
        cover.changed = None;
        cover.look_at = now + LOOK_EVERY;
        if !cover.current.as_ref().is_some_and(in_memory) {
            cover.current = None;
        }
        let open_settings = effective_settings_from(settings, nv12_mods, gl_uuids);
        let loader = Loader::spawn(opener, play.clone(), open_settings, target);
        let old = std::mem::replace(
            &mut cover.state,
            State::Opening {
                loader,
                retry: false,
                loaded_target: target,
                from_optimized: false,
            },
        );
        retire_cover_state(old, &mut cover.dmabuf_ids, retired, evicted_buffers);
    }

    check_resize_upgrade(
        cover, play, now, opt, opt_opener, settings, nv12_mods, gl_uuids, retired,
    );

    if let State::Ready(src) = &mut cover.state {
        // a cover shown in several windows is polled once per frame
        if cover.polled_in != frame_no {
            cover.polled_in = frame_no;
            match src.poll(now) {
                Ok(Some(f)) => cover.set_current(f),
                Ok(None) => {}
                Err(e) => {
                    // a video reads its file as it plays: one written over in place
                    // breaks it, and that is no error of the new file's
                    let waiting = cover.written_over(&play.path);
                    let old = std::mem::replace(&mut cover.state, State::Failed { waiting });
                    retire_cover_state(old, &mut cover.dmabuf_ids, retired, evicted_buffers);
                    if waiting {
                        retire_upgrade(cover.upgrade.take(), retired);
                        cover.resize_debounce = None;
                        cover.pending_error = None;
                        cover.wait_for_the_file(now);
                    } else {
                        let msg = format!("noshare-cover: {e}");
                        if cover.upgrade.is_some() {
                            cover.pending_error = Some(msg);
                        } else {
                            notifier.push(msg);
                        }
                        cover.current = None;
                        cover.look_at = now + LOOK_EVERY;
                    }
                }
            }
        }
    }

    if let Some(frame) = &cover.current
        && (cover.pinned_in != frame_no
            || cover.pinned_id != cover.id
            || cover.pinned_gen != frame.generation)
    {
        frame_pins.push(frame.clone());
        cover.pinned_in = frame_no;
        cover.pinned_id = cover.id;
        cover.pinned_gen = frame.generation;
    }

    match &cover.current {
        Some(frame) => Ok(CoverView {
            id: cover.id,
            frame,
        }),
        None => Err(cover.id),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::CpuFrame;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicUsize;

    // Opens per path: the opener runs on loader threads and tests run in
    // parallel, so each test counts only its own paths.
    static OPENS: Mutex<Vec<String>> = Mutex::new(Vec::new());

    fn opens(path: &str) -> usize {
        OPENS.lock().unwrap().iter().filter(|p| *p == path).count()
    }

    /// A 1x1 frame whose pixel is `value`.
    fn pixel(generation: u64, value: u8) -> Frame {
        Frame {
            generation,
            data: FrameData::Cpu(CpuFrame::from_bgra(
                1,
                1,
                vec![value, value, value, 255].into(),
            )),
        }
    }

    struct Solid(u64);
    impl Source for Solid {
        fn kind(&self) -> Kind {
            Kind::Still
        }
        fn poll(&mut self, _: Instant) -> Result<Option<Frame>, MediaError> {
            self.0 += 1;
            Ok(Some(Frame {
                generation: self.0,
                data: FrameData::Cpu(CpuFrame::from_bgra(1, 1, vec![0; 4].into())),
            }))
        }
    }

    /// A real file opened as a picture, the way `StillSource` is: its one frame is handed
    /// out once, as generation 1. The pixel is the file's first byte.
    struct Picture(Option<Frame>);
    impl Source for Picture {
        fn kind(&self) -> Kind {
            Kind::Still
        }
        fn poll(&mut self, _: Instant) -> Result<Option<Frame>, MediaError> {
            Ok(self.0.take())
        }
    }

    static CLOSED: AtomicUsize = AtomicUsize::new(0);
    const STICKY: Duration = Duration::from_millis(200);

    /// Takes a while to close, like a video joining its decode thread. With `fails` its
    /// polls after the first one (the loader's) fail.
    struct Sticky {
        fails: bool,
        polls: u64,
    }
    impl Source for Sticky {
        fn kind(&self) -> Kind {
            Kind::Video
        }
        fn poll(&mut self, _: Instant) -> Result<Option<Frame>, MediaError> {
            self.polls += 1;
            if self.fails && self.polls > 1 {
                return Err(MediaError::Video {
                    path: "sticky".into(),
                    reason: "broke".into(),
                });
            }
            Ok(Some(pixel(self.polls, 0)))
        }
    }
    impl Drop for Sticky {
        fn drop(&mut self) {
            std::thread::sleep(STICKY);
            CLOSED.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// A clip read as it plays, the way a video's thread reads its file: its first frame
    /// (the pixel is the file's first byte), then nothing new while the file is the one it
    /// opened. A file written over breaks it, as does one that is gone; one that starts
    /// with `~` breaks anyway, after its first frame was shown.
    struct Rereads {
        path: std::path::PathBuf,
        opened: Vec<u8>,
        first: Option<Frame>,
        polls: u32,
    }
    impl Source for Rereads {
        fn kind(&self) -> Kind {
            Kind::Video
        }
        fn poll(&mut self, _: Instant) -> Result<Option<Frame>, MediaError> {
            self.polls += 1;
            if let Some(f) = self.first.take() {
                return Ok(Some(f));
            }
            let read = std::fs::read(&self.path).ok();
            // the loader's poll, the one that takes it on screen, the next frame's
            let reason = if self.opened.first() == Some(&b'~') && self.polls > 3 {
                "broke"
            } else if read.as_ref() != Some(&self.opened) {
                "MKV: None"
            } else {
                return Ok(None);
            };
            Err(MediaError::Video {
                path: self.path.display().to_string(),
                reason: reason.into(),
            })
        }
    }

    static TARGETS: Mutex<Vec<(u32, u32)>> = Mutex::new(Vec::new());
    static REFUSED: AtomicBool = AtomicBool::new(false);

    /// Records the sizes it is told; its next frame is always 40 ms away.
    struct Sized;
    impl Source for Sized {
        fn kind(&self) -> Kind {
            Kind::Video
        }
        fn poll(&mut self, _: Instant) -> Result<Option<Frame>, MediaError> {
            Ok(Some(Frame {
                generation: 1,
                data: FrameData::Cpu(CpuFrame::from_bgra(1, 1, vec![0; 4].into())),
            }))
        }
        fn set_target(&mut self, width: u32, height: u32) {
            TARGETS.lock().unwrap().push((width, height));
        }
        fn next_frame_in(&mut self, _: Instant) -> Option<Duration> {
            Some(Duration::from_millis(40))
        }
        fn refuse_video_memory(&mut self) {
            REFUSED.store(true, Ordering::SeqCst);
        }
    }

    /// Slow to open and to produce its first frame, like a big video.
    struct Slow {
        ready_at: Instant,
    }
    impl Source for Slow {
        fn kind(&self) -> Kind {
            Kind::Video
        }
        fn poll(&mut self, now: Instant) -> Result<Option<Frame>, MediaError> {
            if now < self.ready_at {
                return Ok(None);
            }
            Ok(Some(Frame {
                generation: 1,
                data: FrameData::Cpu(CpuFrame::from_bgra(1, 1, vec![0; 4].into())),
            }))
        }
    }

    /// Like `Sticky`, with its own counter so tests run in parallel without sharing `CLOSED`.
    struct SlowClose;
    impl Source for SlowClose {
        fn kind(&self) -> Kind {
            Kind::Video
        }
        fn poll(&mut self, _: Instant) -> Result<Option<Frame>, MediaError> {
            Ok(Some(pixel(1, 0)))
        }
    }
    impl Drop for SlowClose {
        fn drop(&mut self) {
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn opener(p: &PlayParams, _: &Settings) -> Result<Box<dyn Source>, MediaError> {
        let path = p.path.to_str().unwrap();
        OPENS.lock().unwrap().push(path.to_string());
        match path {
            "/missing" | "/missing-backoff" => Err(MediaError::Missing(path.into())),
            "/bad" => Err(MediaError::UnknownFormat(".xyz".into())),
            "/sized" => Ok(Box::new(Sized)),
            "/slow-close" => Ok(Box::new(SlowClose)),
            "/sticky" | "/sticky-again" => Ok(Box::new(Sticky {
                fails: false,
                polls: 0,
            })),
            "/sticky-fails" => Ok(Box::new(Sticky {
                fails: true,
                polls: 0,
            })),
            "/slow" => {
                std::thread::sleep(Duration::from_millis(150));
                Ok(Box::new(Slow {
                    ready_at: Instant::now() + Duration::from_millis(150),
                }))
            }
            "/slow-unload" => {
                UNLOAD_ENTERED.store(true, Ordering::Release);
                std::thread::sleep(Duration::from_millis(120));
                UNLOAD_DONE.store(true, Ordering::Release);
                Ok(Box::new(Solid(0)))
            }
            // files in a `scratch` directory, opened as media::open would: a file that isn't
            // there is missing, one that starts with `!` is broken, a clip (.mp4) is sticky,
            // a .webm is read as it plays (see `Rereads`)
            _ if p.path.starts_with(std::env::temp_dir()) => match std::fs::read(&p.path) {
                Err(_) => Err(MediaError::Missing(path.into())),
                // half of it, and the copy goes on while it is opened
                Ok(b) if b.first() == Some(&b'!') && path.ends_with(".copying") => {
                    std::fs::write(&p.path, b"whole picture").unwrap();
                    Err(MediaError::Open {
                        path: path.into(),
                        reason: "broken".into(),
                    })
                }
                Ok(b) if path.ends_with(".webm") => Ok(Box::new(Rereads {
                    path: p.path.clone(),
                    first: Some(pixel(1, b[0])),
                    opened: b,
                    polls: 0,
                })),
                Ok(b) if b.first() == Some(&b'!') => Err(MediaError::Open {
                    path: path.into(),
                    reason: "broken".into(),
                }),
                Ok(_) if path.ends_with(".mp4") => Ok(Box::new(Sticky {
                    fails: false,
                    polls: 0,
                })),
                Ok(b) => Ok(Box::new(Picture(Some(pixel(1, b[0]))))),
            },
            _ => Ok(Box::new(Solid(0))),
        }
    }

    /// An empty directory of this test's own.
    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("nsc-reg-{}-{name}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// What the shim shows of the covers: it keeps a texture per cover id and makes it
    /// again only when a frame's generation differs from the one it has (`textureFor`).
    #[derive(Default)]
    struct Textures(HashMap<u64, (u64, u8)>);

    impl Textures {
        /// The pixel the shim draws for what `resolve` returned.
        fn show(&mut self, view: Option<CoverView<'_>>) -> Option<u8> {
            let view = view?;
            let FrameData::Cpu(f) = &view.frame.data else {
                panic!("pixels expected");
            };
            let texture = self.0.entry(view.id).or_insert((u64::MAX, 0));
            if texture.0 != view.frame.generation {
                *texture = (view.frame.generation, f.pixels[0]);
            }
            Some(texture.1)
        }
    }

    /// Resolve until the loader thread has delivered (or the state settled).
    fn settle(r: &mut Registry, p: &PlayParams) -> Option<u64> {
        let end = Instant::now() + Duration::from_secs(5);
        loop {
            r.begin_frame();
            let now = Instant::now();
            if let Some(v) = r.resolve(p, (0, 0), now) {
                return Some(v.frame.generation);
            }
            let opening = matches!(
                r.covers.get(p).map(|c| &c.state),
                Some(State::Opening { .. })
            );
            if !opening || Instant::now() > end {
                return None;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    fn play(path: &str) -> PlayParams {
        PlayParams {
            path: path.into(),
            speed: 1.0,
            looped: true,
            max_fps: 0,
        }
    }

    fn defaults() -> Settings {
        Settings {
            path_cover: "/default".into(),
            ..Settings::default()
        }
    }

    /// Registry with settings; no cover is opened until capture starts.
    fn reg() -> Registry {
        let mut r = Registry::with_opener(opener);
        r.set_settings(defaults(), None);
        r
    }

    #[test]
    fn a_file_replaced_in_place_is_opened_again_once_it_settles() {
        let dir = scratch("replaced");
        let file = dir.join("replaced.png");
        std::fs::write(&file, b"one").unwrap();
        let path = file.to_str().unwrap();
        let p = play(path);
        let mut shown = Textures::default();

        let mut r = reg();
        settle(&mut r, &p).expect("cover loaded");
        let id = r.id_of(&p).unwrap();
        let t = Instant::now();
        let mut frame = |r: &mut Registry, at: Instant| {
            r.begin_frame();
            shown.show(r.resolve(&p, (0, 0), at))
        };

        // a look a second later: the same file, nothing happens
        assert_eq!(frame(&mut r, t + LOOK_EVERY), Some(b'o'));
        assert_eq!(opens(path), 1);

        // the file changes: not opened at the first look (it may still be written)
        std::fs::write(&file, b"another one").unwrap();
        assert_eq!(frame(&mut r, t + LOOK_EVERY * 2), Some(b'o'));
        assert_eq!(opens(path), 1);
        // changed again in between: still waiting
        std::fs::write(&file, b"the last one").unwrap();
        frame(&mut r, t + LOOK_EVERY * 3);
        assert_eq!(opens(path), 1);
        // the same at two looks: opened again, the old picture stays until the new one is
        // there (or it is already)
        assert!(frame(&mut r, t + LOOK_EVERY * 4).is_some());
        assert!(loaded(&r, &p));
        // the new picture, under a new id: the shim's texture of the old file, which had
        // the same generation, is not shown for it
        assert_eq!(frame(&mut r, t + LOOK_EVERY * 4), Some(b't'));
        assert_eq!(opens(path), 2);
        assert_ne!(r.id_of(&p), Some(id));
        assert_eq!(r.len(), 1);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_picture_replaced_on_a_still_screen_shows_up() {
        let dir = scratch("still-screen");
        let file = dir.join("cover.png");
        std::fs::write(&file, b"red").unwrap();
        let path = file.to_str().unwrap();
        let p = play(path);
        let mut shown = Textures::default();

        let mut r = reg();
        settle(&mut r, &p).expect("cover loaded");
        let t = Instant::now();
        r.begin_frame();
        assert_eq!(shown.show(r.resolve(&p, (0, 0), t)), Some(b'r'));
        let id = r.id_of(&p).unwrap();

        // From here on nothing renders: the shim only asks when the cover changes next,
        // and that is never now while the picture is the same.
        std::fs::write(&file, b"green").unwrap();
        let first = r.next_frame_in(id, t + LOOK_EVERY).expect("looked at");
        assert!(first > Duration::ZERO && first <= LOOK_EVERY, "{first:?}");
        assert_eq!(
            opens(path),
            1,
            "a file that just changed may still be written"
        );
        let opening = r.next_frame_in(id, t + LOOK_EVERY * 2).expect("looked at");
        assert!(opening <= OPENING_STEP, "{opening:?}: being opened again");
        assert_eq!(r.id_of(&p), Some(id), "the id the shim asks by stays");
        assert!(loaded(&r, &p));
        assert_eq!(opens(path), 2);
        assert_eq!(
            r.next_frame_in(id, t + LOOK_EVERY * 2),
            Some(Duration::ZERO),
            "the new picture is there: repaint"
        );

        // the repaint
        r.begin_frame();
        assert_eq!(
            shown.show(r.resolve(&p, (0, 0), t + LOOK_EVERY * 2)),
            Some(b'g')
        );
        let new = r.id_of(&p).unwrap();
        assert_ne!(new, id);
        let wait = r.next_frame_in(new, t + LOOK_EVERY * 2).unwrap();
        assert!(wait > Duration::ZERO, "and then nothing to repaint");
        assert_eq!(
            r.next_frame_in(id, t + LOOK_EVERY * 2),
            Some(Duration::ZERO),
            "asked by the old id (the cover's box on a monitor not drawn since): repaint it"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_replaced_picture_shows_up_on_every_captured_monitor() {
        let dir = scratch("two-monitors");
        let file = dir.join("cover.png");
        std::fs::write(&file, b"red").unwrap();
        let p = play(file.to_str().unwrap());
        // the shim's textures are per cover id; each monitor draws its box by its own frame
        let (mut a, mut b) = (Textures::default(), Textures::default());

        let mut r = reg();
        settle(&mut r, &p).expect("cover loaded");
        let t = Instant::now();
        for shown in [&mut a, &mut b] {
            r.begin_frame();
            assert_eq!(shown.show(r.resolve(&p, (0, 0), t)), Some(b'r'));
        }
        let id = r.id_of(&p).unwrap(); // both monitors' boxes have it

        std::fs::write(&file, b"green").unwrap();
        r.next_frame_in(id, t + LOOK_EVERY);
        r.next_frame_in(id, t + LOOK_EVERY * 2);
        assert!(loaded(&r, &p));
        // monitor A has a capture frame of its own first and takes the new picture
        r.begin_frame();
        assert_eq!(
            a.show(r.resolve(&p, (0, 0), t + LOOK_EVERY * 2)),
            Some(b'g')
        );
        let new = r.id_of(&p).unwrap();
        assert_ne!(new, id);
        // B's box, still asked about by the old id, shows the old picture: repaint it
        let soon = t + LOOK_EVERY * 2 + OPENING_STEP;
        assert_eq!(r.next_frame_in(id, soon), Some(Duration::ZERO));
        r.begin_frame();
        assert_eq!(b.show(r.resolve(&p, (0, 0), soon)), Some(b'g'));
        // from then on both boxes have the new id, and the picture is the same
        assert!(
            r.next_frame_in(new, soon)
                .is_some_and(|d| d > Duration::ZERO)
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_broken_file_fixed_on_a_still_screen_shows_up() {
        let dir = scratch("fixed");
        let file = dir.join("cover.png");
        std::fs::write(&file, b"!half").unwrap();
        let p = play(file.to_str().unwrap());
        let mut shown = Textures::default();

        let mut r = reg();
        assert!(settle(&mut r, &p).is_none());
        assert!(r.notifier().pop().is_some(), "reported");
        let id = r.id_of(&p).unwrap();
        let t = Instant::now();
        assert_eq!(
            r.next_frame_in(id, t),
            None,
            "permanent failure stops pump polling"
        );

        std::fs::write(&file, b"whole picture").unwrap();
        r.next_frame_in(id, t + LOOK_EVERY);
        r.next_frame_in(id, t + LOOK_EVERY * 2);
        assert!(loaded(&r, &p));
        assert_eq!(
            r.next_frame_in(id, t + LOOK_EVERY * 2),
            Some(Duration::ZERO)
        );
        r.begin_frame();
        assert_eq!(
            shown.show(r.resolve(&p, (0, 0), t + LOOK_EVERY * 2)),
            Some(b'w')
        );
        assert!(r.notifier().pop().is_none());

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_missing_file_is_looked_for_without_repainting() {
        let dir = scratch("appears");
        let file = dir.join("later.png");
        let path = file.to_str().unwrap();
        let p = play(path);
        let mut shown = Textures::default();

        let mut r = reg();
        assert!(settle(&mut r, &p).is_none());
        let id = r.id_of(&p).unwrap();
        let t = Instant::now();
        // looked for once a second, and never "repaint now" for it
        for i in 1..=3 {
            let wait = r.next_frame_in(id, t + LOOK_EVERY * i).unwrap();
            assert!(wait > Duration::ZERO, "look {i}: {wait:?}");
        }
        assert_eq!(opens(path), 1);

        // it appears: opened at the next look that finds it the same, and the repaint
        // comes once it is open
        std::fs::write(&file, b"here").unwrap();
        r.next_frame_in(id, t + LOOK_EVERY * 4);
        assert_eq!(opens(path), 1, "it may still be being copied");
        r.next_frame_in(id, t + LOOK_EVERY * 5);
        assert!(loaded(&r, &p));
        assert_eq!(opens(path), 2);
        assert_eq!(
            r.next_frame_in(id, t + LOOK_EVERY * 5),
            Some(Duration::ZERO)
        );
        r.begin_frame();
        assert_eq!(
            shown.show(r.resolve(&p, (0, 0), t + LOOK_EVERY * 5)),
            Some(b'h')
        );
        assert!(r.notifier().pop().is_some(), "missing, reported once");
        assert!(r.notifier().pop().is_none());

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_file_that_appears_is_opened_once_it_stops_changing() {
        let dir = scratch("copied-in");
        let file = dir.join("cover.png");
        let path = file.to_str().unwrap();
        let p = play(path);

        let mut r = reg();
        assert!(settle(&mut r, &p).is_none());
        assert!(r.notifier().pop().is_some(), "missing, reported");
        let id = r.id_of(&p).unwrap();
        let t = Instant::now();

        // being copied in: half of it at one look, all of it at the next
        std::fs::write(&file, b"!half").unwrap();
        r.next_frame_in(id, t + LOOK_EVERY);
        std::fs::write(&file, b"whole picture").unwrap();
        r.next_frame_in(id, t + LOOK_EVERY * 2);
        assert_eq!(opens(path), 1, "not opened while it changes");
        // the same at the next look: opened, and it opens fine
        r.next_frame_in(id, t + LOOK_EVERY * 3);
        assert!(loaded(&r, &p));
        assert_eq!(opens(path), 2);
        r.begin_frame();
        let mut shown = Textures::default();
        assert_eq!(
            shown.show(r.resolve(&p, (0, 0), t + LOOK_EVERY * 3)),
            Some(b'w')
        );
        assert!(r.notifier().pop().is_none(), "no error for the half file");

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_picture_replaced_twice_shows_up_on_a_monitor_left_behind() {
        let dir = scratch("twice");
        let file = dir.join("cover.png");
        std::fs::write(&file, b"red").unwrap();
        let p = play(file.to_str().unwrap());
        let (mut a, mut b) = (Textures::default(), Textures::default());

        let mut r = reg();
        settle(&mut r, &p).expect("cover loaded");
        let t = Instant::now();
        for shown in [&mut a, &mut b] {
            r.begin_frame();
            assert_eq!(shown.show(r.resolve(&p, (0, 0), t)), Some(b'r'));
        }
        let first = r.id_of(&p).unwrap(); // both monitors' boxes have it
        // another cover, whose id comes between this one's
        let other = play("/other");
        settle(&mut r, &other).expect("other cover loaded");
        let other_id = r.id_of(&other).unwrap();

        // replaced twice; monitor A has capture frames and takes each new picture, B none
        let mut at = t;
        for (content, pixel) in [(&b"green"[..], b'g'), (b"blue", b'b')] {
            let asked = r.id_of(&p).unwrap();
            std::fs::write(&file, content).unwrap();
            at += LOOK_EVERY;
            r.next_frame_in(asked, at);
            at += LOOK_EVERY;
            r.next_frame_in(asked, at);
            assert!(loaded(&r, &p));
            r.begin_frame();
            assert_eq!(a.show(r.resolve(&p, (0, 0), at)), Some(pixel));
        }
        let last = r.id_of(&p).unwrap();
        assert!(
            first < other_id && other_id < last,
            "{first} {other_id} {last}"
        );

        // B's box, still asked about by the first id, shows the first picture: repaint it
        assert_eq!(r.next_frame_in(first, at), Some(Duration::ZERO));
        r.begin_frame();
        assert_eq!(b.show(r.resolve(&p, (0, 0), at)), Some(b'b'));
        // the other cover's id is still its own: nothing to repaint for it
        assert!(
            r.next_frame_in(other_id, at)
                .is_some_and(|d| d > Duration::ZERO)
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_default_file_still_being_copied_in_is_opened_once_it_stops_changing() {
        let dir = scratch("default-copied-in");
        let file = dir.join("noshare-cover.copying");
        std::fs::write(&file, b"!half").unwrap();
        let path = file.to_str().unwrap();

        // the default file is found the moment it is there, and opened at once (prewarm)
        let mut r = Registry::with_opener(opener);
        r.set_settings(
            Settings {
                path_cover: file.clone(),
                ..Settings::default()
            },
            None,
        );
        let p = r.default_play();
        assert!(settle(&mut r, &p).is_none(), "the half file didn't open");
        assert!(
            r.notifier().pop().is_none(),
            "the file changed while it was opened: not reported"
        );

        // looked at like a replaced file: opened once it is the same at two looks
        let id = r.id_of(&p).unwrap();
        let t = Instant::now();
        r.next_frame_in(id, t);
        assert_eq!(opens(path), 1, "not while it may change");
        r.next_frame_in(id, t + LOOK_EVERY);
        assert!(loaded(&r, &p));
        assert_eq!(opens(path), 2);
        r.begin_frame();
        let mut shown = Textures::default();
        assert_eq!(
            shown.show(r.resolve(&p, (0, 0), t + LOOK_EVERY)),
            Some(b'w')
        );
        assert!(r.notifier().pop().is_none());

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_video_broken_by_its_file_written_over_waits_for_the_new_file() {
        let dir = scratch("written-over");
        let file = dir.join("clip.webm");
        std::fs::write(&file, b"red").unwrap();
        let path = file.to_str().unwrap();
        let p = play(path);
        let mut shown = Textures::default();

        let mut r = reg();
        settle(&mut r, &p).expect("clip loaded");
        let t = Instant::now();
        let mut frame = |r: &mut Registry, at: Instant| {
            r.begin_frame();
            shown.show(r.resolve(&p, (0, 0), at))
        };
        assert_eq!(frame(&mut r, t), Some(b'r'));

        // an encoder writes straight to the file: the clip breaks while it plays
        std::fs::write(&file, b"green, half written").unwrap();
        assert_eq!(frame(&mut r, t), Some(b'r'), "the picture stays");
        assert!(r.notifier().pop().is_none(), "not reported");
        assert!(matches!(
            r.covers[&p].state,
            State::Failed { waiting: true }
        ));
        // still being written at the next look, done at the one after: opened at the third
        frame(&mut r, t);
        std::fs::write(&file, b"green").unwrap();
        assert_eq!(frame(&mut r, t + LOOK_EVERY), Some(b'r'));
        assert_eq!(opens(path), 1, "not while it changes");
        frame(&mut r, t + LOOK_EVERY * 2);
        assert!(loaded(&r, &p));
        assert_eq!(opens(path), 2);
        assert_eq!(frame(&mut r, t + LOOK_EVERY * 2), Some(b'g'));
        assert_eq!(
            frame(&mut r, t + LOOK_EVERY * 2),
            Some(b'g'),
            "and it plays"
        );
        assert!(r.notifier().pop().is_none());

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_file_put_back_as_it_was_after_breaking_a_video_is_opened_again() {
        let dir = scratch("put-back");
        let file = dir.join("clip.webm");
        std::fs::write(&file, b"red").unwrap();
        let path = file.to_str().unwrap();
        let p = play(path);
        let mut shown = Textures::default();

        let mut r = reg();
        settle(&mut r, &p).expect("clip loaded");
        let id = r.id_of(&p).unwrap();
        let t = Instant::now();
        let mut frame = |r: &mut Registry, at: Instant| {
            r.begin_frame();
            shown.show(r.resolve(&p, (0, 0), at))
        };
        assert_eq!(frame(&mut r, t), Some(b'r'));
        let modified = std::fs::metadata(&file).unwrap().modified().unwrap();

        // written over, which breaks the clip, then put back as it was (`cp -p` of a copy)
        std::fs::write(&file, b"another clip").unwrap();
        assert_eq!(frame(&mut r, t), Some(b'r'));
        std::fs::write(&file, b"red").unwrap();
        let f = std::fs::File::options().write(true).open(&file).unwrap();
        f.set_modified(modified).unwrap();
        drop(f);
        frame(&mut r, t);
        frame(&mut r, t + LOOK_EVERY);
        assert!(loaded(&r, &p));
        assert_eq!(opens(path), 2, "opened again");
        assert_eq!(frame(&mut r, t + LOOK_EVERY), Some(b'r'));
        assert_ne!(r.id_of(&p), Some(id), "a new source");
        assert!(r.notifier().pop().is_none());

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_video_that_breaks_on_an_unchanged_or_gone_file_is_reported() {
        let dir = scratch("breaks");
        for (name, content) in [("broken.webm", &b"~clip"[..]), ("gone.webm", b"clip")] {
            let file = dir.join(name);
            std::fs::write(&file, content).unwrap();
            let path = file.to_str().unwrap();
            let p = play(path);
            let mut shown = Textures::default();

            let mut r = reg();
            settle(&mut r, &p).expect("clip loaded");
            let t = Instant::now();
            r.begin_frame();
            assert_eq!(shown.show(r.resolve(&p, (0, 0), t)), Some(content[0]));
            if name == "gone.webm" {
                std::fs::remove_file(&file).unwrap();
            }
            // it breaks after its first frame was shown: reported once, the black box
            for i in 0..3 {
                r.begin_frame();
                assert_eq!(
                    shown.show(r.resolve(&p, (0, 0), t + LOOK_EVERY * i)),
                    None,
                    "{name}"
                );
            }
            let note = r.notifier().pop().expect(name);
            assert!(note.contains(path), "{name}: {note}");
            assert!(r.notifier().pop().is_none(), "{name}: once");
            assert_eq!(opens(path), 1, "{name}: not opened again");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Runs `f` and says whether it was quick: well under a sticky source's close.
    fn quick(f: impl FnOnce()) -> bool {
        let t = Instant::now();
        f();
        t.elapsed() < STICKY / 4
    }

    #[test]
    fn sources_are_closed_off_the_render_path() {
        let dir = scratch("sticky");
        let file = dir.join("clip.mp4");
        std::fs::write(&file, b"one").unwrap();
        let clip = play(file.to_str().unwrap());
        let mut r = reg();

        // a source that fails: dropped by the resolve that finds out
        let fails = play("/sticky-fails");
        r.warm(&fails, Instant::now());
        assert!(loaded(&r, &fails));
        r.begin_frame();
        assert!(quick(|| assert!(
            r.resolve(&fails, (0, 0), Instant::now()).is_none()
        )));

        // a file replaced on disk: the old source goes when the new one is being opened
        settle(&mut r, &clip).expect("clip loaded");
        std::fs::write(&file, b"two!").unwrap();
        let t = Instant::now();
        for i in 1..=2 {
            r.begin_frame();
            assert!(quick(|| {
                r.resolve(&clip, (0, 0), t + LOOK_EVERY * i);
            }));
        }
        assert!(loaded(&r, &clip));
        assert_eq!(opens(file.to_str().unwrap()), 2);

        // a settings change
        settle(&mut r, &play("/sticky")).expect("loaded");
        assert!(quick(|| r.set_settings(
            Settings {
                speed: 5.0,
                ..defaults()
            },
            None
        )));

        // eviction
        settle(&mut r, &play("/sticky-again")).expect("loaded");
        assert!(quick(|| r.end_frame(Instant::now() + EVICT_AFTER * 2)));
        r.begin_frame(); // reaps, without waiting either
        assert_eq!(r.len(), 0, "unused covers are all evicted");

        // unload: everything is closed by the time the registry is gone (the failed one,
        // the clip before and after, /sticky and /sticky-again)
        drop(r);
        assert_eq!(CLOSED.load(Ordering::SeqCst), 5);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn want_is_the_largest_size_asked_for_lately() {
        let t = Instant::now();
        let mut w = Want::default();
        assert_eq!(w.target(), (0, 0), "nothing asked: its own size");
        w.add((300, 200), t);
        w.add((800, 100), t);
        assert_eq!(w.target(), (800, 200));
        // the next stretch has the small window only, the large one still counts
        w.add((300, 200), t + Want::STRETCH);
        assert_eq!(w.target(), (800, 200));
        // one more and it is forgotten
        w.add((300, 200), t + Want::STRETCH * 2);
        assert_eq!(w.target(), (300, 200));
        // drawn at its own size somewhere
        w.add((0, 0), t + Want::STRETCH * 2);
        assert_eq!(w.target(), (0, 0));
        // unused for long: starts over
        w.add((10, 10), t + Want::STRETCH * 10);
        assert_eq!(w.target(), (10, 10));
    }

    #[test]
    fn source_is_told_the_size_and_asked_for_its_next_frame() {
        let mut r = reg();
        let p = play("/sized");
        settle(&mut r, &p).expect("cover loaded"); // at its own size
        assert!(
            TARGETS.lock().unwrap().is_empty(),
            "own size is the default"
        );

        // later, when the first resolve no longer counts
        let now = Instant::now() + Want::STRETCH * 2;
        r.begin_frame();
        let id = r.resolve(&p, (640, 360), now).unwrap().id;
        r.resolve(&p, (320, 180), now); // a second, smaller window in the same frame
        r.begin_frame();
        r.resolve(&p, (640, 360), now);
        assert_eq!(*TARGETS.lock().unwrap(), [(640, 360)], "told once");
        r.resolve(&p, (1280, 200), now);
        r.resolve(&p, (0, 0), now);
        assert_eq!(
            *TARGETS.lock().unwrap(),
            [(640, 360), (1280, 360), (0, 0)],
            "grows right away, a window at the cover's own size lifts the limit"
        );

        assert_eq!(r.next_frame_in(id, now), Some(Duration::from_millis(40)));
        assert_eq!(r.next_frame_in(id + 1000, now), None, "no such cover");
        assert_eq!(r.id_of(&p), Some(id));

        // a frame in video memory the compositor can't show: the source is told, by id
        r.refuse_video_memory(id + 1000);
        assert!(!REFUSED.load(Ordering::SeqCst));
        r.refuse_video_memory(id);
        assert!(REFUSED.load(Ordering::SeqCst));
        assert!(
            r.resolve(&p, (0, 0), now).is_some(),
            "a frame of pixels stays"
        );

        // a cover that is still being opened is looked at again shortly
        let slow = play("/slow");
        r.begin_frame();
        assert!(r.resolve(&slow, (0, 0), Instant::now()).is_none());
        let opening = r.id_of(&slow).expect("it exists already");
        assert_eq!(r.next_frame_in(opening, Instant::now()), Some(OPENING_STEP));
        // a still cover: nothing new until its file is looked at again
        let def = play("/default");
        settle(&mut r, &def).expect("default loaded");
        let still = r.id_of(&def).unwrap();
        r.begin_frame();
        let now = Instant::now();
        r.resolve(&def, (0, 0), now);
        let wait = r.next_frame_in(still, now).unwrap();
        assert!(wait > Duration::ZERO && wait <= LOOK_EVERY, "{wait:?}");
    }

    #[test]
    fn default_cover_is_lazy_and_evicted_when_idle() {
        let mut r = reg();
        assert_eq!(r.len(), 0, "settings alone must not open any cover");
        let def = play("/default");
        settle(&mut r, &def).expect("opened lazily on first resolve");
        assert_eq!(r.len(), 1);
        r.end_frame(Instant::now() + EVICT_AFTER * 2);
        assert_eq!(r.len(), 0, "default cover is evicted like any other cover");
    }

    #[test]
    fn gc_force_evicts_all_and_reaps_workers() {
        let mut r = reg();
        settle(&mut r, &play("/slow-close")).expect("video loaded");
        let epoch = r.epoch();
        // force eviction drops all covers, bumps epoch, and retires video off-thread
        assert!(
            r.gc(true, Instant::now()),
            "closing worker is still running"
        );
        assert_eq!(r.len(), 0);
        assert_eq!(r.epoch(), epoch + 1);
        // follow-up gc(false) reaps the worker once finished
        let end = Instant::now() + Duration::from_secs(5);
        while r.gc(false, Instant::now()) && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(!r.gc(false, Instant::now()), "nothing left pending");
    }

    #[test]
    fn wait_first_waits_briefly_for_cold_cover() {
        let mut r = reg();
        // Fast cold cover on frame 0 with wait_first: returns a frame immediately
        r.set_wait_first(true);
        r.begin_frame();
        assert!(
            r.resolve(&play("/default"), (0, 0), Instant::now())
                .is_some(),
            "cold cover ready on first frame"
        );
        r.end_frame(Instant::now());
        // end_frame clears wait_first: next frame is strictly non-blocking
        r.begin_frame();
        let t = Instant::now();
        assert!(r.resolve(&play("/slow"), (0, 0), Instant::now()).is_none());
        assert!(
            t.elapsed() < Duration::from_millis(50),
            "subsequent frame did not wait: {:?}",
            t.elapsed()
        );
    }

    #[test]
    fn shared_cover_polled_once_per_frame() {
        let mut r = reg();
        let now = Instant::now();
        let g1 = settle(&mut r, &play("/a")).expect("cover loaded");
        let g2 = r
            .resolve(&play("/a"), (0, 0), now)
            .unwrap()
            .frame
            .generation;
        assert_eq!(g1, g2, "second window in same frame reuses the frame");
        r.begin_frame();
        assert_eq!(
            r.resolve(&play("/a"), (0, 0), now)
                .unwrap()
                .frame
                .generation,
            g1 + 1
        );
        assert_eq!(r.len(), 1, "only /a");
    }

    #[test]
    fn opening_does_not_block_the_render_path() {
        let mut r = reg();
        let p = play("/slow");
        r.begin_frame();
        let t = Instant::now();
        assert!(
            r.resolve(&p, (0, 0), Instant::now()).is_none(),
            "nothing to draw yet"
        );
        assert!(
            t.elapsed() < Duration::from_millis(50),
            "resolve returned in {:?}, it must not wait for the open",
            t.elapsed()
        );
        assert_eq!(
            r.next_frame_in(r.id_of(&p).unwrap(), Instant::now()),
            Some(OPENING_STEP),
            "a cover being opened has the shim look again shortly"
        );
        assert_eq!(settle(&mut r, &p), Some(1), "first frame arrives later");
    }

    #[test]
    fn warmed_cover_is_ready_on_first_resolve() {
        let mut r = reg();
        let p = play("/warm");
        r.warm(&p, Instant::now());
        r.warm(&p, Instant::now());
        assert!(loaded(&r, &p), "loader finished");
        assert_eq!(opens("/warm"), 1, "warming twice opens once");
        r.begin_frame();
        assert!(
            r.resolve(&p, (0, 0), Instant::now()).is_some(),
            "the first capture after warming already has a frame"
        );
    }

    /// Wait until the cover's loader thread is done (its result is ready to be
    /// picked up by the next resolve), with a timeout instead of a fixed sleep.
    fn loaded(r: &Registry, p: &PlayParams) -> bool {
        let end = Instant::now() + Duration::from_secs(5);
        loop {
            let done = match r.covers.get(p).map(|c| &c.state) {
                Some(State::Opening { loader, .. }) => loader.finished(),
                Some(_) => true,
                None => false,
            };
            if done || Instant::now() > end {
                return done;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn dropping_an_opening_cover_does_not_block() {
        let mut r = reg();
        r.begin_frame();
        assert!(r.resolve(&play("/slow"), (0, 0), Instant::now()).is_none());
        // a settings change drops every cover, including the one being opened
        // (the slow opener takes 150 ms): that must not wait for it
        let t = Instant::now();
        r.set_settings(
            Settings {
                speed: 3.0,
                ..defaults()
            },
            None,
        );
        assert!(
            t.elapsed() < Duration::from_millis(50),
            "set_settings took {:?}",
            t.elapsed()
        );
        assert_eq!(r.retired.loaders.len(), 1, "the loader is parked");

        // eviction the same way
        r.begin_frame();
        let now = Instant::now();
        assert!(r.resolve(&play("/slow"), (0, 0), now).is_none());
        let t = Instant::now();
        r.end_frame(now + EVICT_AFTER * 2);
        assert!(t.elapsed() < Duration::from_millis(50));
        assert_eq!(r.retired.loaders.len(), 2);

        // finished loaders are reaped at the start of a frame
        let end = Instant::now() + Duration::from_secs(5);
        while !r.retired.loaders.iter().all(Loader::finished) && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(2));
        }
        r.begin_frame();
        assert!(r.retired.loaders.is_empty());
    }

    static UNLOAD_ENTERED: AtomicBool = AtomicBool::new(false);
    static UNLOAD_DONE: AtomicBool = AtomicBool::new(false);

    #[test]
    fn unload_joins_parked_loaders() {
        UNLOAD_ENTERED.store(false, Ordering::Release);
        UNLOAD_DONE.store(false, Ordering::Release);
        let mut r = reg();
        r.begin_frame();
        assert!(
            r.resolve(&play("/slow-unload"), (0, 0), Instant::now())
                .is_none()
        );
        // Wait until the loader thread has entered the opener; otherwise
        // set_settings() can cancel it before opener() runs on a busy runner.
        let entered_deadline = Instant::now() + Duration::from_secs(5);
        while !UNLOAD_ENTERED.load(Ordering::Acquire) && Instant::now() < entered_deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            UNLOAD_ENTERED.load(Ordering::Acquire),
            "loader thread entered opener"
        );
        r.set_settings(
            Settings {
                speed: 4.0,
                ..defaults()
            },
            None,
        );
        assert_eq!(r.retired.loaders.len(), 1);
        let t = Instant::now();
        drop(r); // plugin unload: the parked loader is joined, not leaked
        assert!(
            UNLOAD_DONE.load(Ordering::Acquire),
            "drop waited for the parked loader to finish"
        );
        assert!(
            t.elapsed() >= Duration::from_millis(50),
            "drop waited for the loader ({:?})",
            t.elapsed()
        );
    }

    #[test]
    fn empty_path_is_silent() {
        let mut r = reg();
        let now = Instant::now();
        r.begin_frame();
        assert!(r.resolve(&play(""), (0, 0), now).is_none());
        assert!(r.notifier().pop().is_none());
    }

    #[test]
    fn errors_notify_once() {
        let mut r = reg();
        assert!(settle(&mut r, &play("/bad")).is_none());
        let now = Instant::now();
        for _ in 0..3 {
            r.begin_frame();
            assert!(r.resolve(&play("/bad"), (0, 0), now).is_none());
        }
        assert!(r.notifier().pop().is_some());
        assert!(r.notifier().pop().is_none());
    }

    #[test]
    fn settings_change_resets_everything() {
        let mut r = reg();
        let now = Instant::now();
        settle(&mut r, &play("/a")).expect("cover loaded");
        let id = r.resolve(&play("/a"), (0, 0), now).unwrap().id;
        let epoch = r.epoch();
        r.set_settings(
            Settings {
                speed: 2.0,
                ..defaults()
            },
            None,
        );
        assert_eq!(r.epoch(), epoch + 1);
        assert_eq!(r.len(), 0, "everything reset, nothing opened eagerly");
        settle(&mut r, &play("/a")).expect("cover loaded");
        assert_ne!(
            r.resolve(&play("/a"), (0, 0), now).unwrap().id,
            id,
            "new cover id after reset"
        );
    }

    #[test]
    fn same_settings_do_not_reset() {
        let mut r = reg();
        let e = r.epoch();
        r.set_settings(defaults(), None);
        assert_eq!(r.epoch(), e);
    }

    #[test]
    fn unused_covers_are_evicted() {
        let mut r = reg();
        let now = Instant::now();
        r.begin_frame();
        r.resolve(&play("/a"), (0, 0), now);
        r.resolve(&play("/b"), (0, 0), now);
        r.end_frame(now + Duration::from_secs(2));
        assert_eq!(r.len(), 2);
        // /b is on a captured monitor that doesn't repaint: the shim keeps asking about it
        let b = r.id_of(&play("/b")).unwrap();
        r.next_frame_in(b, now + EVICT_AFTER);
        r.end_frame(now + EVICT_AFTER + Duration::from_secs(1));
        assert_eq!(r.len(), 1, "/a evicted, /b kept");
        assert!(r.id_of(&play("/b")).is_some());
    }

    #[test]
    fn missing_file_is_retried_with_backoff() {
        let mut r = reg();
        let p = play("/missing-backoff");
        assert!(settle(&mut r, &p).is_none());
        let now = Instant::now();
        for i in 0..10 {
            r.begin_frame();
            r.resolve(&p, (0, 0), now + Duration::from_millis(i * 10));
        }
        // first open only; retries happen after the backoff and only if the file appears
        assert_eq!(opens("/missing-backoff"), 1);
        assert!(r.notifier().pop().is_some(), "missing file reported once");
        assert!(r.notifier().pop().is_none());
    }

    #[test]
    fn still_cover_opens_at_display_size_shrinks_in_memory_and_reopens_on_grow() {
        let dir = scratch("still-sized");
        let file = dir.join("cover.png");
        crate::media::still::write_png(&file, 64, 48, &[0, 200, 100, 255].repeat(64 * 48));
        let p = play(file.to_str().unwrap());

        let mut r = Registry::default();
        r.set_settings(Settings::default(), None);
        let t0 = Instant::now();

        // Cold open at 30x20: first frame arrives already halved to 32x24
        r.set_wait_first(true);
        r.begin_frame();
        let v1 = r.resolve(&p, (30, 20), t0).expect("cold still ready");
        let id1 = v1.id;
        let gen1 = v1.frame.generation;
        assert_eq!(v1.frame.data.size(), (32, 24));
        r.end_frame(t0);

        // Shrink after Want forgets the larger stretch: halves in memory without reopening
        let t1 = t0 + Want::STRETCH * 3;
        r.begin_frame();
        let v2 = r.resolve(&p, (10, 10), t1).expect("shrunk in memory");
        assert_eq!(v2.id, id1, "in-memory shrink keeps cover id");
        assert!(v2.frame.generation > gen1, "generation bumped on shrink");
        assert_eq!(v2.frame.data.size(), (16, 12));
        r.end_frame(t1);

        // Grow to full size: keeps old 16x12 frame visible while async reopen runs
        let t2 = t1 + Duration::from_millis(10);
        r.begin_frame();
        let v3 = r
            .resolve(&p, (64, 48), t2)
            .expect("old lower-res frame stays visible during reopen");
        assert_eq!(v3.id, id1);
        assert_eq!(v3.frame.data.size(), (16, 12));
        r.end_frame(t2);

        assert!(loaded(&r, &p), "async grow loader finished");
        assert_eq!(
            r.next_frame_in(id1, t2),
            Some(Duration::ZERO),
            "ready to repaint with sharper frame"
        );
        r.begin_frame();
        let v4 = r.resolve(&p, (64, 48), t2).expect("sharper frame landed");
        assert_ne!(v4.id, id1, "reopened source gets a fresh cover id");
        assert_eq!(v4.frame.data.size(), (64, 48));
        assert!(r.notifier().pop().is_none());

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn growing_a_still_cover_whose_file_was_deleted_keeps_existing_frame() {
        let dir = scratch("still-deleted-grow");
        let file = dir.join("cover.png");
        crate::media::still::write_png(&file, 64, 48, &[255, 128, 0, 255].repeat(64 * 48));
        let p = play(file.to_str().unwrap());

        let mut r = Registry::default();
        r.set_settings(Settings::default(), None);
        let t0 = Instant::now();
        r.set_wait_first(true);
        r.begin_frame();
        let v1 = r.resolve(&p, (10, 10), t0).expect("halved frame ready");
        assert_eq!(v1.frame.data.size(), (16, 12));
        let id1 = v1.id;
        r.end_frame(t0);

        // File disappears on disk, then window maximizes
        std::fs::remove_file(&file).unwrap();
        let t1 = t0 + Duration::from_millis(10);
        r.begin_frame();
        let v2 = r
            .resolve(&p, (64, 48), t1)
            .expect("existing frame stays up when file is gone");
        assert_eq!(v2.id, id1);
        assert_eq!(v2.frame.data.size(), (16, 12));
        assert!(r.notifier().pop().is_none(), "no spurious missing error");

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn warm_sized_opens_at_hinted_size_and_upgrades_if_larger_window_resolves() {
        let dir = scratch("warm-sized");
        let file = dir.join("cover.png");
        crate::media::still::write_png(&file, 64, 48, &[10, 20, 30, 255].repeat(64 * 48));
        let p = play(file.to_str().unwrap());

        let mut r = Registry::default();
        r.set_settings(Settings::default(), None);
        let t0 = Instant::now();
        r.warm_sized(&p, (10, 10), t0);
        assert!(loaded(&r, &p));

        // First resolve at same small size immediately gets the prewarmed 16x12 frame
        r.begin_frame();
        let v1 = r.resolve(&p, (10, 10), t0).expect("prewarmed frame ready");
        assert_eq!(v1.frame.data.size(), (16, 12));
        let id1 = v1.id;

        // Second larger window in the same frame triggers async upgrade without black flash
        let v2 = r
            .resolve(&p, (64, 48), t0)
            .expect("existing frame shown while upgrading");
        assert_eq!(v2.id, id1);
        assert_eq!(v2.frame.data.size(), (16, 12));
        r.end_frame(t0);

        assert!(loaded(&r, &p));
        r.begin_frame();
        let v3 = r.resolve(&p, (64, 48), t0).expect("upgraded frame");
        assert_ne!(v3.id, id1);
        assert_eq!(v3.frame.data.size(), (64, 48));

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn evicted_cover_id_between_reopened_ids_returns_none() {
        let dir = scratch("id-collision");
        let file = dir.join("a.png");
        std::fs::write(&file, b"red").unwrap();
        let a = play(file.to_str().unwrap());
        let b = play("/other-evicted");

        let mut r = reg();
        settle(&mut r, &a).expect("a loaded");
        let a_id1 = r.id_of(&a).unwrap();
        settle(&mut r, &b).expect("b loaded");
        let b_id = r.id_of(&b).unwrap();

        let t0 = Instant::now();
        // Replace A on disk so A gets a new id > b_id.
        std::fs::write(&file, b"green").unwrap();
        r.next_frame_in(a_id1, t0 + LOOK_EVERY);
        r.next_frame_in(a_id1, t0 + LOOK_EVERY * 2);
        assert!(loaded(&r, &a));
        r.begin_frame();
        assert!(r.resolve(&a, (0, 0), t0 + LOOK_EVERY * 2).is_some());
        let a_id2 = r.id_of(&a).unwrap();
        assert!(a_id1 < b_id && b_id < a_id2, "{a_id1} {b_id} {a_id2}");

        // Evict B while keeping A alive.
        let t_evict = t0 + EVICT_AFTER * 2;
        r.begin_frame();
        assert!(r.resolve(&a, (0, 0), t_evict).is_some());
        r.end_frame(t_evict);
        assert_eq!(r.len(), 1);
        assert!(r.id_of(&b).is_none());

        // B's evicted id must NOT collide with A's earlier id history!
        assert_eq!(r.next_frame_in(b_id, t_evict), None);
        // A's own earlier id still triggers an immediate repaint on stale monitors.
        assert_eq!(r.next_frame_in(a_id1, t_evict), Some(Duration::ZERO));

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn cold_zero_target_does_not_pin_full_size() {
        let t = Instant::now();
        let mut w = Want::default();
        w.add((0, 0), t);
        assert_eq!(w.target(), (0, 0));
        // First real window size takes effect immediately instead of waiting 2*STRETCH.
        w.add((640, 360), t + Duration::from_millis(16));
        assert_eq!(w.target(), (640, 360));
    }

    #[test]
    fn soft_idle_refuse_cpu_nv12_and_evicted_buffers() {
        static SOFT_IDLE_CALLS: AtomicUsize = AtomicUsize::new(0);
        static CPU_NV12_REFUSED: AtomicBool = AtomicBool::new(false);

        struct Tracked {
            evicted: Vec<u64>,
        }
        impl Source for Tracked {
            fn kind(&self) -> Kind {
                Kind::Video
            }
            fn poll(&mut self, _: Instant) -> Result<Option<Frame>, MediaError> {
                Ok(Some(pixel(1, 42)))
            }
            fn refuse_cpu_nv12(&mut self) {
                CPU_NV12_REFUSED.store(true, Ordering::SeqCst);
            }
            fn idle(&mut self, soft: bool) {
                if soft {
                    SOFT_IDLE_CALLS.fetch_add(1, Ordering::SeqCst);
                    self.evicted.extend([101, 102, 103]);
                }
            }
            fn take_evicted_buffers(&mut self) -> Vec<u64> {
                std::mem::take(&mut self.evicted)
            }
        }
        fn open_tracked(_: &PlayParams, _: &Settings) -> Result<Box<dyn Source>, MediaError> {
            Ok(Box::new(Tracked {
                evicted: Vec::new(),
            }))
        }

        let mut r = Registry::with_opener(open_tracked);
        r.set_nv12_modifiers(vec![0x1234, 0x5678]);
        r.set_settings(defaults(), None);
        assert_eq!(r.settings().nv12_mods, vec![0x1234, 0x5678]);
        // Setting identical config preserves nv12_mods without bumping epoch.
        let epoch = r.epoch();
        r.set_settings(defaults(), None);
        assert_eq!(r.epoch(), epoch);

        let p = play("/tracked");
        settle(&mut r, &p).expect("tracked loaded");
        let id = r.id_of(&p).unwrap();

        r.refuse_cpu_nv12(id);
        assert!(CPU_NV12_REFUSED.load(Ordering::SeqCst));

        let t0 = Instant::now();
        r.begin_frame();
        assert!(r.resolve(&p, (320, 180), t0).is_some());
        r.end_frame(t0);
        assert_eq!(SOFT_IDLE_CALLS.load(Ordering::SeqCst), 0);

        // Untouched for >= SOFT_IDLE_AFTER (2s) triggers soft-idle once and queues evicted ids.
        r.end_frame(t0 + SOFT_IDLE_AFTER);
        assert_eq!(SOFT_IDLE_CALLS.load(Ordering::SeqCst), 1);
        r.end_frame(t0 + SOFT_IDLE_AFTER + Duration::from_millis(500));
        assert_eq!(SOFT_IDLE_CALLS.load(Ordering::SeqCst), 1);

        let mut buf = [0u64; 2];
        assert_eq!(r.take_evicted_buffers(&mut buf), 2);
        assert_eq!(buf, [101, 102]);
        assert_eq!(r.take_evicted_buffers(&mut buf), 1);
        assert_eq!(buf[0], 103);
        assert_eq!(r.take_evicted_buffers(&mut buf), 0);

        // Resolving again clears soft_idled so another 2s pause triggers soft-idle again.
        let t1 = t0 + SOFT_IDLE_AFTER + Duration::from_secs(1);
        r.begin_frame();
        assert!(r.resolve(&p, (320, 180), t1).is_some());
        r.end_frame(t1);
        r.end_frame(t1 + SOFT_IDLE_AFTER);
        assert_eq!(SOFT_IDLE_CALLS.load(Ordering::SeqCst), 2);

        // Non-looped cover must NOT soft-idle at 2s (preserves final frame until 5s eviction).
        let once = PlayParams {
            path: "/tracked-once".into(),
            speed: 1.0,
            looped: false,
            max_fps: 0,
        };
        settle(&mut r, &once).expect("non-looped tracked loaded");
        let t2 = t1 + SOFT_IDLE_AFTER + Duration::from_secs(1);
        r.begin_frame();
        assert!(r.resolve(&once, (320, 180), t2).is_some());
        r.end_frame(t2);
        let calls_before = SOFT_IDLE_CALLS.load(Ordering::SeqCst);
        r.end_frame(t2 + SOFT_IDLE_AFTER);
        assert_eq!(SOFT_IDLE_CALLS.load(Ordering::SeqCst), calls_before);
        // Still evicts cleanly at EVICT_AFTER.
        r.end_frame(t2 + EVICT_AFTER);
        assert!(r.id_of(&once).is_none());
    }

    #[test]
    fn set_gl_uuids_persists_across_set_settings() {
        let mut r = Registry::with_opener(opener);
        let driver = [0xAA; 16];
        let devices = vec![[0x11; 16], [0x22; 16]];
        r.set_gl_uuids(driver, devices.clone());
        let expected = Some(GlUuids {
            driver,
            devices: devices.clone(),
        });
        assert_eq!(r.settings().gl_uuids, expected);

        r.set_settings(defaults(), None);
        assert_eq!(r.settings().gl_uuids, expected);
        let epoch = r.epoch();
        // Identical config does not bump epoch when gl_uuids is preserved.
        r.set_settings(defaults(), None);
        assert_eq!(r.epoch(), epoch);
        // Identical gl_uuids is a no-op; updating after set_settings updates live settings.
        r.set_gl_uuids(driver, devices);
        let next_driver = [0xBB; 16];
        r.set_gl_uuids(next_driver, vec![[0x33; 16]]);
        assert_eq!(
            r.settings().gl_uuids,
            Some(GlUuids {
                driver: next_driver,
                devices: vec![[0x33; 16]],
            })
        );
    }

    #[test]
    fn rule_cache_reuses_entries_and_invalidates_on_set_settings() {
        let mut r = reg();
        let now = Instant::now();
        r.begin_frame();
        // Whitespace-only overrides hit default path and do not populate rule_cache.
        let _ = r.resolve_rule(Some("  "), None, Some(""), Some(" "), (0, 0), now);
        assert!(r.rule_cache.is_empty());

        // Repeated calls with same (or differently padded) override reuse one cached entry.
        let _ = r.resolve_rule(Some("/rule-a"), Some("2.0"), None, Some("30"), (0, 0), now);
        let _ = r.resolve_rule(
            Some(" /rule-a "),
            Some("2.0 "),
            None,
            Some(" 30 "),
            (0, 0),
            now,
        );
        assert_eq!(r.rule_cache.len(), 1);
        assert_eq!(r.rule_cache[0].play.speed, 2.0);
        assert!(r.rule_cache[0].play.looped);
        assert_eq!(r.rule_cache[0].play.max_fps, 30);

        // Invalid rule_fps warns once and falls back to global max_fps.
        let _ = r.resolve_rule(Some("/rule-b"), None, None, Some("nope"), (0, 0), now);
        assert_eq!(r.rule_cache[1].play.max_fps, 0);
        assert!(
            r.notifier()
                .pop()
                .is_some_and(|m| m.contains("invalid rule fps"))
        );

        // Changing global settings invalidates rule_cache so inherited fields update.
        r.set_settings(
            Settings {
                looped: false,
                max_fps: 24,
                ..defaults()
            },
            None,
        );
        assert!(r.rule_cache.is_empty());
        r.begin_frame();
        let _ = r.resolve_rule(Some("/rule-a"), Some("2.0"), None, None, (0, 0), now);
        assert_eq!(r.rule_cache.len(), 1);
        assert!(!r.rule_cache[0].play.looped);
        assert_eq!(r.rule_cache[0].play.max_fps, 24);

        // Cache stays bounded at MAX_RULE_CACHE.
        for i in 0..(MAX_RULE_CACHE + 8) {
            let p = format!("/rule-{i}");
            let _ = r.resolve_rule(Some(&p), None, None, None, (0, 0), now);
        }
        assert_eq!(r.rule_cache.len(), MAX_RULE_CACHE);
    }

    #[test]
    fn failed_cover_returns_none_from_next_frame_in() {
        let mut r = reg();
        let bad = play("/bad");
        assert!(settle(&mut r, &bad).is_none());
        let bad_id = r.id_of(&bad).unwrap();
        let now = Instant::now();
        assert_eq!(r.next_frame_in(bad_id, now), None);

        // Runtime failure on an unchanged source also returns None from next_frame_in
        // (isolated opener so it does not touch `Sticky`'s shared `CLOSED` counter).
        struct RuntimeFail(u64);
        impl Source for RuntimeFail {
            fn kind(&self) -> Kind {
                Kind::Video
            }
            fn poll(&mut self, _: Instant) -> Result<Option<Frame>, MediaError> {
                self.0 += 1;
                if self.0 > 1 {
                    return Err(MediaError::Video {
                        path: "/runtime-fail".into(),
                        reason: "broke".into(),
                    });
                }
                Ok(Some(pixel(1, 0)))
            }
        }
        fn open_runtime_fail(_: &PlayParams, _: &Settings) -> Result<Box<dyn Source>, MediaError> {
            Ok(Box::new(RuntimeFail(0)))
        }
        let mut r2 = Registry::with_opener(open_runtime_fail);
        r2.set_settings(defaults(), None);
        let fails = play("/runtime-fail");
        r2.warm(&fails, now);
        assert!(loaded(&r2, &fails));
        r2.begin_frame();
        assert!(r2.resolve(&fails, (0, 0), now).is_none());
        let fails_id = r2.id_of(&fails).unwrap();
        assert_eq!(r2.next_frame_in(fails_id, now), None);
    }

    mod opt_tests {
        use super::*;

        static ORIG_OPENS: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());
        static OPT_OPENS: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());
        static SLOW_DROPS: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

        fn count_path(log: &Mutex<Vec<PathBuf>>, path: &Path) -> usize {
            log.lock().unwrap().iter().filter(|p| p == &path).count()
        }

        fn pixel_value(view: &CoverView<'_>) -> u8 {
            match &view.frame.data {
                FrameData::Cpu(c) => c.pixels[0],
                #[cfg(target_os = "linux")]
                FrameData::DmaBuf(_) => 0,
            }
        }

        struct ConstVideo {
            value: u8,
            frame_gen: u64,
        }
        impl Source for ConstVideo {
            fn kind(&self) -> Kind {
                Kind::Video
            }
            fn poll(&mut self, _: Instant) -> Result<Option<Frame>, MediaError> {
                self.frame_gen += 1;
                Ok(Some(pixel(self.frame_gen, self.value)))
            }
            fn next_frame_in(&mut self, _: Instant) -> Option<Duration> {
                Some(Duration::from_millis(16))
            }
        }

        struct SlowDropVideo {
            path: PathBuf,
            value: u8,
            frame_gen: u64,
        }
        impl Source for SlowDropVideo {
            fn kind(&self) -> Kind {
                Kind::Video
            }
            fn poll(&mut self, _: Instant) -> Result<Option<Frame>, MediaError> {
                self.frame_gen += 1;
                Ok(Some(pixel(self.frame_gen, self.value)))
            }
            fn next_frame_in(&mut self, _: Instant) -> Option<Duration> {
                Some(Duration::from_millis(16))
            }
        }
        impl Drop for SlowDropVideo {
            fn drop(&mut self) {
                std::thread::sleep(Duration::from_millis(80));
                SLOW_DROPS.lock().unwrap().push(self.path.clone());
            }
        }

        fn fake_orig_opener(
            play: &PlayParams,
            _: &Settings,
        ) -> Result<Box<dyn Source>, MediaError> {
            ORIG_OPENS.lock().unwrap().push(play.path.clone());
            let name = play.path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name.starts_with("fail_") {
                return Err(MediaError::Video {
                    path: play.path.display().to_string(),
                    reason: "unsupported 4:4:4".into(),
                });
            }
            if name.starts_with("slow_") {
                return Ok(Box::new(SlowDropVideo {
                    path: play.path.clone(),
                    value: 11,
                    frame_gen: 0,
                }));
            }
            Ok(Box::new(ConstVideo {
                value: 11,
                frame_gen: 0,
            }))
        }

        fn fake_opt_opener(
            media: &OptimizedMedia,
            play: &PlayParams,
            _: &Settings,
        ) -> Result<Box<dyn Source>, MediaError> {
            OPT_OPENS.lock().unwrap().push(play.path.clone());
            if let OptimizedMedia::DiskPath(p) = media
                && p == Path::new("opt-fail")
            {
                return Err(MediaError::Open {
                    path: play.path.display().to_string(),
                    reason: "corrupt cached file".into(),
                });
            }
            Ok(Box::new(ConstVideo {
                value: 99,
                frame_gen: 0,
            }))
        }

        #[derive(Default)]
        struct FakeOptState {
            lookup_hit: Option<OptimizedMedia>,
            submitted: Vec<OptKey>,
            senders: VecDeque<mpsc::SyncSender<OptResult>>,
            cancels: usize,
            cancel_all_calls: usize,
            clear_ram_calls: usize,
            shutdown_calls: usize,
            busy: bool,
        }

        struct FakeHandle {
            rx: Receiver<OptResult>,
            cancelled: bool,
            state: Arc<Mutex<FakeOptState>>,
        }

        impl MockOptHandle for FakeHandle {
            fn try_recv(&mut self) -> Option<OptResult> {
                self.rx.try_recv().ok()
            }
            fn cancel(&mut self) {
                if !self.cancelled {
                    self.cancelled = true;
                    self.state.lock().unwrap().cancels += 1;
                }
            }
        }

        impl Drop for FakeHandle {
            fn drop(&mut self) {
                self.cancel();
            }
        }

        struct FakePool(Arc<Mutex<FakeOptState>>);

        impl MockOptPool for FakePool {
            fn lookup(&self, _key: &OptKey, _cache_dir: Option<&Path>) -> Option<OptimizedMedia> {
                self.0.lock().unwrap().lookup_hit.clone()
            }
            fn submit(&self, key: OptKey, _cache_dir: Option<PathBuf>) -> Box<dyn MockOptHandle> {
                let (tx, rx) = mpsc::sync_channel(1);
                let mut st = self.0.lock().unwrap();
                st.submitted.push(key);
                st.senders.push_back(tx);
                Box::new(FakeHandle {
                    rx,
                    cancelled: false,
                    state: Arc::clone(&self.0),
                })
            }
            fn clear_ram_cache(&self) {
                self.0.lock().unwrap().clear_ram_calls += 1;
            }
            fn cancel_all(&self) {
                self.0.lock().unwrap().cancel_all_calls += 1;
            }
            fn is_busy(&self) -> bool {
                self.0.lock().unwrap().busy
            }
            fn shutdown(&mut self) {
                self.0.lock().unwrap().shutdown_calls += 1;
            }
        }

        fn make_opt_registry() -> (Registry, Arc<Mutex<FakeOptState>>) {
            let state = Arc::new(Mutex::new(FakeOptState::default()));
            let mut r = Registry::with_test_optimizer(
                fake_orig_opener,
                fake_opt_opener,
                Box::new(FakePool(Arc::clone(&state))),
            );
            r.set_settings(defaults(), None);
            (r, state)
        }

        fn wait_pixel(
            r: &mut Registry,
            p: &PlayParams,
            size: (u32, u32),
            want: u8,
            must_never_be_none: bool,
        ) -> u64 {
            let deadline = Instant::now() + Duration::from_secs(3);
            loop {
                let now = Instant::now();
                r.begin_frame();
                let res = r.resolve(p, size, now);
                if let Some(v) = res {
                    let id = v.id;
                    let px = pixel_value(&v);
                    r.end_frame(now);
                    if px == want {
                        return id;
                    }
                } else {
                    assert!(!must_never_be_none, "black frame observed during hot-swap");
                    r.end_frame(now);
                }
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for pixel {want}"
                );
                std::thread::sleep(Duration::from_millis(2));
            }
        }

        #[test]
        fn optimize_hot_swap_zero_black_frame_and_off_thread_retire() {
            let dir = scratch("opt-hotswap");
            let file = dir.join("slow_clip.mp4");
            std::fs::write(&file, b"video-bytes").unwrap();
            let p = play(file.to_str().unwrap());

            let (mut r, st) = make_opt_registry();
            let id_orig = wait_pixel(&mut r, &p, (1920, 1080), 11, false);
            assert_eq!(st.lock().unwrap().submitted.len(), 1);
            assert_eq!(st.lock().unwrap().submitted[0].bucket, (1920, 1080));

            // Deliver optimized media and verify seamless swap with 0 black frames.
            let tx = st.lock().unwrap().senders.pop_front().unwrap();
            tx.send(OptResult::Ready(OptimizedMedia::DiskPath("opt-ok".into())))
                .unwrap();
            let t_swap = Instant::now();
            let id_opt = wait_pixel(&mut r, &p, (1920, 1080), 99, true);
            assert_ne!(id_opt, id_orig);
            // Hot-swap retired SlowDropVideo off-thread instead of stalling resolve.
            assert!(
                t_swap.elapsed() < Duration::from_secs(1),
                "hot-swap stalled render loop"
            );
            // Earlier id wakes immediately so other monitors & closing animations refresh.
            assert_eq!(
                r.next_frame_in(id_orig, Instant::now()),
                Some(Duration::ZERO)
            );
            // Reap retired off-thread closer and confirm old heavy source was dropped.
            let deadline = Instant::now() + Duration::from_secs(2);
            while count_path(&SLOW_DROPS, &file) == 0 {
                r.gc(false, Instant::now());
                assert!(Instant::now() < deadline, "retired source never dropped");
                std::thread::sleep(Duration::from_millis(5));
            }
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn optimize_zero_ms_cache_hit_and_broken_cache_fallback() {
            let dir = scratch("opt-cache-hit");
            let file_hit = dir.join("hit.mp4");
            let file_bad = dir.join("badcache.mp4");
            std::fs::write(&file_hit, b"hit-bytes").unwrap();
            std::fs::write(&file_bad, b"bad-bytes").unwrap();

            let (mut r, st) = make_opt_registry();
            st.lock().unwrap().lookup_hit = Some(OptimizedMedia::DiskPath("opt-ok".into()));
            let p_hit = play(file_hit.to_str().unwrap());
            wait_pixel(&mut r, &p_hit, (1920, 1080), 99, false);
            assert_eq!(
                count_path(&ORIG_OPENS, &file_hit),
                0,
                "0 ms cache hit must never open original file"
            );
            assert!(st.lock().unwrap().submitted.is_empty());

            // Corrupted cached file silently falls back to original without notifying.
            st.lock().unwrap().lookup_hit = Some(OptimizedMedia::DiskPath("opt-fail".into()));
            let p_bad = play(file_bad.to_str().unwrap());
            wait_pixel(&mut r, &p_bad, (1920, 1080), 11, false);
            assert_eq!(count_path(&ORIG_OPENS, &file_bad), 1);
            assert!(r.notifier().pop().is_none());
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn optimize_rescues_failed_original_and_flushes_error_if_skipped() {
            let dir = scratch("opt-rescue");
            let f_ok = dir.join("fail_rescued.mp4");
            let f_skip = dir.join("fail_skipped.mp4");
            std::fs::write(&f_ok, b"444-bytes").unwrap();
            std::fs::write(&f_skip, b"444-bytes-2").unwrap();

            let (mut r, st) = make_opt_registry();
            let p_ok = play(f_ok.to_str().unwrap());
            let now = Instant::now();
            r.warm_sized(&p_ok, (1920, 1080), now);
            assert!(loaded(&r, &p_ok));
            r.begin_frame();
            assert!(r.resolve(&p_ok, (1920, 1080), now).is_none());
            r.end_frame(now);
            let id_ok = r.id_of(&p_ok).unwrap();
            // Original failed, but upgrade is in flight -> error held & pump stays alive.
            assert!(r.notifier().pop().is_none());
            assert_eq!(r.next_frame_in(id_ok, now), Some(OPT_POLL_STEP));

            // Background optimization finishes -> next_frame_in returns 0 immediately so
            // static monitors repaint and run poll_upgrade(), rescuing the cover.
            let tx = st.lock().unwrap().senders.pop_front().unwrap();
            tx.send(OptResult::Ready(OptimizedMedia::DiskPath("opt-ok".into())))
                .unwrap();
            assert_eq!(r.next_frame_in(id_ok, now), Some(Duration::ZERO));
            wait_pixel(&mut r, &p_ok, (1920, 1080), 99, false);
            assert!(r.notifier().pop().is_none());

            // Second failed cover whose optimization is Skipped -> next_frame_in returns 0
            // once to wake resolve(), which surfaces the held error and stops the pump.
            let p_skip = play(f_skip.to_str().unwrap());
            r.warm_sized(&p_skip, (1920, 1080), now);
            assert!(loaded(&r, &p_skip));
            r.begin_frame();
            assert!(r.resolve(&p_skip, (1920, 1080), now).is_none());
            r.end_frame(now);
            let id_skip = r.id_of(&p_skip).unwrap();
            assert!(r.notifier().pop().is_none());
            assert_eq!(r.next_frame_in(id_skip, now), Some(OPT_POLL_STEP));

            let tx2 = st.lock().unwrap().senders.pop_front().unwrap();
            tx2.send(OptResult::Skipped).unwrap();
            assert_eq!(r.next_frame_in(id_skip, now), Some(Duration::ZERO));
            r.begin_frame();
            assert!(r.resolve(&p_skip, (1920, 1080), now).is_none());
            r.end_frame(now);
            assert!(
                r.notifier()
                    .pop()
                    .is_some_and(|m| m.contains("unsupported 4:4:4"))
            );
            assert_eq!(r.next_frame_in(id_skip, now), None);
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn optimize_discards_stale_swap_and_ignores_opt_load_error() {
            let dir = scratch("opt-stale");
            let f_stale = dir.join("stale.mp4");
            let f_err = dir.join("opterr.mp4");
            std::fs::write(&f_stale, b"v1").unwrap();
            std::fs::write(&f_err, b"v1").unwrap();

            let (mut r, st) = make_opt_registry();
            let p_stale = play(f_stale.to_str().unwrap());
            wait_pixel(&mut r, &p_stale, (1920, 1080), 11, false);
            // Replace file on disk before optimizer completes -> stale result discarded.
            std::fs::write(&f_stale, b"v2-longer-content").unwrap();
            let tx = st.lock().unwrap().senders.pop_front().unwrap();
            tx.send(OptResult::Ready(OptimizedMedia::DiskPath("opt-ok".into())))
                .unwrap();
            let now = Instant::now();
            r.begin_frame();
            let v = r.resolve(&p_stale, (1920, 1080), now).unwrap();
            assert_eq!(pixel_value(&v), 11);
            r.end_frame(now);
            assert_eq!(count_path(&OPT_OPENS, &f_stale), 0);

            // Failed Upgrade::Loading is silently ignored without disturbing original playback.
            let p_err = play(f_err.to_str().unwrap());
            wait_pixel(&mut r, &p_err, (1920, 1080), 11, false);
            let tx2 = st.lock().unwrap().senders.pop_front().unwrap();
            tx2.send(OptResult::Ready(OptimizedMedia::DiskPath(
                "opt-fail".into(),
            )))
            .unwrap();
            let deadline = Instant::now() + Duration::from_secs(2);
            while count_path(&OPT_OPENS, &f_err) == 0 {
                let t = Instant::now();
                r.begin_frame();
                let v = r.resolve(&p_err, (1920, 1080), t).unwrap();
                assert_eq!(pixel_value(&v), 11);
                r.end_frame(t);
                assert!(Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(2));
            }
            // Drain the completed failed Upgrade::Loading and verify 0 notifications.
            for _ in 0..20 {
                let t = Instant::now();
                r.begin_frame();
                let v = r.resolve(&p_err, (1920, 1080), t).unwrap();
                assert_eq!(pixel_value(&v), 11);
                r.end_frame(t);
                std::thread::sleep(Duration::from_millis(2));
            }
            assert!(r.notifier().pop().is_none());
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn optimize_resize_monotone_and_750ms_debounce() {
            let dir = scratch("opt-resize");
            let file = dir.join("resize.mp4");
            std::fs::write(&file, b"video").unwrap();
            let p = play(file.to_str().unwrap());

            let (mut r, st) = make_opt_registry();
            wait_pixel(&mut r, &p, (1280, 720), 11, false);
            assert_eq!(st.lock().unwrap().submitted.len(), 1);
            assert_eq!(st.lock().unwrap().submitted[0].bucket, (1280, 720));

            let tx = st.lock().unwrap().senders.pop_front().unwrap();
            tx.send(OptResult::NotNeeded).unwrap();
            let t0 = Instant::now();
            r.begin_frame();
            assert!(r.resolve(&p, (1280, 720), t0).is_some());
            r.end_frame(t0);

            // Intra-tier and shrink never submit a new optimize job.
            for size in [(1200, 700), (640, 360)] {
                let t = t0 + Duration::from_secs(1);
                r.begin_frame();
                assert!(r.resolve(&p, size, t).is_some());
                r.end_frame(t);
            }
            assert_eq!(st.lock().unwrap().submitted.len(), 1);

            // Upward crossing waits UPGRADE_RESIZE_DEBOUNCE (750 ms); brief spike that
            // shrinks back resets debounce and submits 0 jobs.
            let t1 = t0 + Duration::from_secs(2);
            r.begin_frame();
            assert!(r.resolve(&p, (2560, 1440), t1).is_some());
            r.end_frame(t1);
            let t_early = t1 + Duration::from_millis(500);
            r.begin_frame();
            assert!(r.resolve(&p, (2560, 1440), t_early).is_some());
            r.end_frame(t_early);
            assert_eq!(st.lock().unwrap().submitted.len(), 1);
            // Shrink back resets debounce (after Want::STRETCH window clears old spike).
            let t_back = t_early + Duration::from_secs(2);
            r.begin_frame();
            assert!(r.resolve(&p, (1280, 720), t_back).is_some());
            r.end_frame(t_back);
            assert_eq!(st.lock().unwrap().submitted.len(), 1);

            // Sustained crossing past 750 ms submits upgraded bucket once.
            let t2 = t_back + Duration::from_millis(100);
            r.begin_frame();
            assert!(r.resolve(&p, (2560, 1440), t2).is_some());
            r.end_frame(t2);
            let t_before = t2 + Duration::from_millis(700);
            r.begin_frame();
            assert!(r.resolve(&p, (2560, 1440), t_before).is_some());
            r.end_frame(t_before);
            assert_eq!(st.lock().unwrap().submitted.len(), 1);
            let t_fire = t2 + UPGRADE_RESIZE_DEBOUNCE;
            r.begin_frame();
            assert!(r.resolve(&p, (2560, 1440), t_fire).is_some());
            r.end_frame(t_fire);
            assert_eq!(st.lock().unwrap().submitted.len(), 2);
            assert_eq!(st.lock().unwrap().submitted[1].bucket, (2560, 1440));
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn optimize_gc_settings_and_drop_lifecycle() {
            let dir = scratch("opt-lifecycle");
            let file = dir.join("cancel_me.mp4");
            std::fs::write(&file, b"video").unwrap();
            let p = play(file.to_str().unwrap());

            let (mut r, st) = make_opt_registry();
            wait_pixel(&mut r, &p, (1920, 1080), 11, false);
            assert_eq!(st.lock().unwrap().submitted.len(), 1);
            // Toggling optimize off cancels active handle + in-flight jobs and clears RAM cache.
            r.set_settings(
                Settings {
                    optimize: false,
                    ..defaults()
                },
                None,
            );
            assert_eq!(st.lock().unwrap().cancels, 1);
            assert_eq!(st.lock().unwrap().cancel_all_calls, 1);
            assert_eq!(st.lock().unwrap().clear_ram_calls, 1);

            // gc(true) cancels jobs, clears RAM cache, and reports true while busy.
            st.lock().unwrap().busy = true;
            assert!(r.gc(true, Instant::now()));
            assert_eq!(st.lock().unwrap().cancel_all_calls, 2);
            assert_eq!(st.lock().unwrap().clear_ram_calls, 2);
            st.lock().unwrap().busy = false;
            assert!(!r.gc(false, Instant::now()));

            // Drop cancels and shuts down the optimize pool.
            drop(r);
            assert!(st.lock().unwrap().cancel_all_calls >= 3);
            assert_eq!(st.lock().unwrap().shutdown_calls, 1);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
