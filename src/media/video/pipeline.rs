//! Container -> packets -> decoder -> frames. Concrete demuxers and decoders
//! plug in via traits; looping, fallback cascades, and pace-before-convert live here.

use std::collections::VecDeque;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::frame::{CpuFormat, FrameData};

const TRACE_ENV: &str = "NOSHARE_COVER_DEBUG";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Codec {
    H264,
    Hevc,
    Vp8,
    Vp9,
    Av1,
    Other(String),
}

#[derive(Debug, Clone)]
pub struct VideoInfo {
    pub width: u32,
    pub height: u32,
    pub duration: Option<Duration>,
    pub codec: Codec,
}

#[derive(Debug, Clone, Default)]
pub struct Packet {
    pub pts: Duration,
    pub keyframe: bool,
    pub data: Vec<u8>,
}

#[derive(Debug)]
pub struct DecodedFrame {
    pub pts: Duration,
    pub data: FrameData,
}

pub type PipeResult<T> = Result<T, String>;

pub trait Demuxer: Send {
    fn info(&self) -> &VideoInfo;
    /// `None` means end of file.
    fn next_packet(&mut self) -> PipeResult<Option<Packet>>;
    /// Same as [`next_packet`](Self::next_packet), reusing `pkt`'s buffer capacity.
    /// Returns `false` on end of file.
    fn next_packet_into(&mut self, pkt: &mut Packet) -> PipeResult<bool> {
        match self.next_packet()? {
            Some(p) => {
                *pkt = p;
                Ok(true)
            }
            None => Ok(false),
        }
    }
    /// Nobody is watching: release scratch buffers kept between packets.
    fn idle(&mut self) {}
    /// Rewind to the start (for looping).
    fn rewind(&mut self) -> PipeResult<()>;
    /// Where the video's frames read since the last rewind end by the durations the
    /// container gives them, the last one's included; `None` if it gives none. Unlike
    /// `VideoInfo::duration`, which can be the whole file's (a Matroska file's audio may
    /// run on after the video), this is the video track's alone.
    fn frames_end(&self) -> Option<Duration> {
        None
    }
    /// `VideoInfo::duration` may be where another track ends: the container gives the
    /// whole file's, and the file has more than the video (a Matroska file's audio may run
    /// on after the video).
    fn duration_may_be_another_tracks(&self) -> bool {
        false
    }
    /// True when the container index is known up front to hold exactly one video sample
    /// (e.g. a 1-frame MP4 still cover).
    fn is_single_frame(&self) -> bool {
        false
    }
}

pub trait Decoder: Send {
    fn name(&self) -> &'static str;
    /// Feed a packet and collect ready frames (zero or more).
    fn decode(&mut self, packet: &Packet) -> PipeResult<Vec<DecodedFrame>>;
    /// Same as [`decode`](Self::decode), appending directly into `out` without allocating
    /// a temporary `Vec` per packet.
    fn decode_into(
        &mut self,
        packet: &Packet,
        out: &mut std::collections::VecDeque<DecodedFrame>,
    ) -> PipeResult<()> {
        out.extend(self.decode(packet)?);
        Ok(())
    }
    /// End of stream: return everything still buffered.
    fn flush(&mut self) -> PipeResult<Vec<DecodedFrame>>;
    /// Same as [`flush`](Self::flush), appending directly into `out`.
    fn flush_into(&mut self, out: &mut std::collections::VecDeque<DecodedFrame>) -> PipeResult<()> {
        out.extend(self.flush()?);
        Ok(())
    }
    /// Reset state after a seek.
    fn reset(&mut self);
    /// The size the frames are drawn at, in pixels (0 = unknown). A decoder that hands
    /// out pixels may then make its frames smaller than the video.
    fn set_target(&mut self, _width: u32, _height: u32) {}
    /// Enable or disable direct NV12 CPU output (`R8` + `RG8`) for decoders converting
    /// YUV on the CPU. Ignored by DMA-BUF outputs.
    fn set_output_nv12(&mut self, _enable: bool) {}
    /// The compositor couldn't show CPU NV12 frames: switch CPU output back to BGRA.
    fn refuse_cpu_nv12(&mut self) {
        self.set_output_nv12(false);
    }
    /// Nobody is watching: release what is only kept between frames.
    fn idle(&mut self) {}
    /// Frames in video memory can't be shown: hand out pixels from now on.
    fn refuse_video_memory(&mut self) {}
    /// Pace-before-convert (Vulkan Video): timestamp of the oldest decoded picture queued
    /// in the DPB awaiting conversion into an output buffer, if any.
    fn peek_ready_pts(&self) -> Option<Duration> {
        None
    }
    /// Pace-before-convert (Vulkan Video): convert one oldest decoded picture from the
    /// DPB into `out`. Returns `Ok(true)` if a frame was emitted, `Ok(false)` if none
    /// was queued.
    fn convert_ready(&mut self, _out: &mut VecDeque<DecodedFrame>) -> PipeResult<bool> {
        Ok(false)
    }
    /// Pace-before-convert (Vulkan Video): discard one oldest decoded picture from the
    /// DPB without converting or copying it into an output buffer. Returns `Ok(true)` if
    /// a picture was dropped, `Ok(false)` if none was queued.
    fn drop_ready(&mut self) -> PipeResult<bool> {
        let mut discarded = VecDeque::new();
        self.convert_ready(&mut discarded)
    }
    /// Configure an optional real-time frame-rate cap (`0` = uncapped) and playback speed
    /// so CPU decoders can drop intermediate pictures *before* YUV conversion/downscale.
    fn set_fps_cap(&mut self, _max_fps: u16, _speed: f64) {}
    /// Returns `true` when this decoder already applies the real-time FPS cap internally
    /// before YUV conversion (so `VideoSource` should not double-gate its emitted frames).
    fn handles_fps_cap(&self) -> bool {
        false
    }
    /// Drain `(skipped_count, max_raw_pts)` dropped internally by the decoder's FPS gate
    /// since the last call so `Pipeline` keeps frame count and loop length exact.
    fn take_skipped(&mut self) -> Option<(u32, Duration)> {
        None
    }
    /// Drain DMA-BUF `buffer_id`s whose backing GPU memory has been destroyed or trimmed
    /// since the last call so the shim can evict cached EGLImages immediately.
    fn take_evicted_buffers(&mut self) -> Vec<u64> {
        Vec::new()
    }
}

/// Demuxer + decoder + queue of ready frames.
pub struct Pipeline {
    demux: Box<dyn Demuxer>,
    /// `Some` while a decoder is active; temporarily `None` while dropping a failed
    /// decoder before opening the next spare so GPU VRAM frees first.
    decoder: Option<Box<dyn Decoder>>,
    packet: Packet,
    ready: VecDeque<DecodedFrame>,
    flushed: bool,
    looped: bool,
    /// pts offset added after each loop pass so time stays monotonic.
    loop_offset: Duration,
    /// This pass: packets read, frames out, the first and the last frame's pts, the gap
    /// between the last two frames, and where the pass ends by its frames (the last pts
    /// plus that gap).
    packets: u32,
    frames: u32,
    first_pts: Option<Duration>,
    last_pts: Option<Duration>,
    gap: Duration,
    seen_end: Duration,
    /// This pass ended where the file couldn't be read any further, for this reason.
    cut: Option<String>,
    /// Fallback decoders to try in order if this one refuses the stream before producing
    /// its first frame (see `with_spare` / `with_spares`).
    spares: VecDeque<Spare>,
    /// Failure reasons collected before the first frame is produced.
    attempts: Vec<String>,
    /// Evicted DMA-BUF buffer IDs collected across fallback/idle/reset transitions.
    evicted: Vec<u64>,
    /// a frame came out at least once
    produced: bool,
    /// the size the decoder was last told
    target: (u32, u32),
    /// whether direct CPU NV12 output is enabled for CPU conversion
    cpu_nv12: bool,
    /// whether DMA-BUF video memory export was refused
    video_memory_refused: bool,
    /// real-time FPS cap forwarded to current and fallback decoders (`0` = uncapped)
    max_fps: u16,
    /// sanitized playback speed forwarded alongside `max_fps`
    speed: f64,
    /// optional debug trace path (`NOSHARE_COVER_DEBUG`)
    trace: Option<PathBuf>,
}

/// Opens another decoder for the stream, paired with a short label for combined errors.
pub type SpareFn = Box<dyn FnOnce(&VideoInfo) -> PipeResult<Box<dyn Decoder>> + Send>;

pub struct Spare {
    pub label: &'static str,
    pub open: SpareFn,
}

impl Spare {
    pub fn new(
        label: &'static str,
        open: impl FnOnce(&VideoInfo) -> PipeResult<Box<dyn Decoder>> + Send + 'static,
    ) -> Self {
        Self {
            label,
            open: Box::new(open),
        }
    }
}

/// A pass as long as nothing: one frame, no duration in the container.
const SHORTEST_PASS: Duration = Duration::from_millis(40);

pub enum Next {
    Frame(DecodedFrame),
    /// Video ended and looping is off.
    End,
}

/// Outcome of [`Pipeline::finish_ready`].
pub enum ReadyFrame {
    /// Converted picture ready to present (`pts` includes `loop_offset`).
    Frame(DecodedFrame),
    /// A queued DPB picture was skipped by the GPU decoder as a duplicate
    /// (`show_existing_frame`) already on screen; loop/PTS accounting advanced to `pts`.
    Duplicate { pts: Duration },
    /// No picture was queued, or a pre-first-frame fallback switched decoders cleanly.
    Empty,
}

/// One step of [`Pipeline::next_step_cancellable`], allowing the video worker to pace
/// Vulkan Video DPB pictures before converting them into the 2-slot output ring.
pub enum Step {
    Frame(DecodedFrame),
    /// A picture is decoded in the DPB and ready to convert right before `pts`
    /// (`pts` already includes `loop_offset`).
    Ready {
        pts: Duration,
    },
    /// A looped stream emitted exactly one frame on this pass: the worker can freeze on
    /// frame 0 with 0% CPU/GPU and only call [`Pipeline::unfreeze_single_frame`] if
    /// target size or output format changes.
    Frozen {
        next_pts: Duration,
    },
    /// Video ended and looping is off.
    End,
    /// Stopped early because `cancel` became true.
    Cancelled,
}

impl Pipeline {
    pub fn new(demux: Box<dyn Demuxer>, decoder: Box<dyn Decoder>, looped: bool) -> Self {
        Self {
            demux,
            decoder: Some(decoder),
            packet: Packet::default(),
            ready: Default::default(),
            flushed: false,
            looped,
            loop_offset: Duration::ZERO,
            packets: 0,
            frames: 0,
            first_pts: None,
            last_pts: None,
            gap: Duration::ZERO,
            seen_end: Duration::ZERO,
            cut: None,
            spares: Default::default(),
            attempts: Vec::new(),
            evicted: Vec::new(),
            produced: false,
            target: (0, 0),
            cpu_nv12: false,
            video_memory_refused: false,
            max_fps: 0,
            speed: 1.0,
            trace: std::env::var_os(TRACE_ENV)
                .filter(|v| !v.is_empty())
                .map(PathBuf::from),
        }
    }

    /// A GPU decoder opens for a codec, not for a stream: that this one is 10-bit or
    /// 4:4:4 and the GPU can't do it only shows at the first packets. With a spare
    /// (the CPU decoder, for `backend = auto`) the file is then started over on it.
    pub fn with_spare(
        mut self,
        spare: impl FnOnce(&VideoInfo) -> PipeResult<Box<dyn Decoder>> + Send + 'static,
    ) -> Self {
        self.spares.push_back(Spare::new("CPU", spare));
        self
    }

    /// Appends an ordered cascade of fallback decoders tried before the first frame.
    pub fn with_spares(mut self, spares: impl IntoIterator<Item = Spare>) -> Self {
        self.spares.extend(spares);
        self
    }

    /// Records earlier candidate open errors so a total cascade failure reports every
    /// attempted decoder.
    pub fn with_attempts(mut self, attempts: Vec<String>) -> Self {
        self.attempts = attempts;
        self
    }

    /// Configures whether direct CPU NV12 output is active for the current decoder and
    /// any fallback spares opened later.
    pub fn with_cpu_nv12(mut self, enable: bool) -> Self {
        self.cpu_nv12 = enable;
        if let Some(dec) = &mut self.decoder {
            dec.set_output_nv12(enable);
        }
        self
    }

    fn collect_evicted(&mut self) {
        if let Some(dec) = &mut self.decoder {
            let ids = dec.take_evicted_buffers();
            if !ids.is_empty() {
                self.evicted.extend(ids);
            }
        }
    }

    fn trace_fallback(&self, from: &str, to: &str, why: Option<&String>) {
        let Some(path) = &self.trace else {
            return;
        };
        let why = why.map_or("", String::as_str);
        let line = format!("[noshare-cover] fallback: {from} -> {to} ({why})\n");
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .append(true)
            .create(true)
            .open(path)
        {
            let _ = f.write_all(line.as_bytes());
        }
    }

    /// The decoder failed with `reason`: drop it first (freeing any GPU context/VRAM),
    /// then start over on the next spare that opens, if any remain and nothing has been
    /// shown yet.
    fn fall_back(&mut self, reason: String) -> PipeResult<()> {
        if self.produced {
            return Err(reason);
        }
        self.attempts.push(reason);
        if self.spares.is_empty() {
            return Err(self.attempts.join("; "));
        }
        self.collect_evicted();
        let prev_name = self.decoder.as_deref().map_or("none", Decoder::name);
        // Drop the failed decoder BEFORE opening the next candidate so VkDevice/VADisplay
        // VRAM returns to 0 MiB before allocating the next decoder.
        self.decoder = None;

        let info = self.demux.info().clone();
        while let Some(spare) = self.spares.pop_front() {
            match (spare.open)(&info) {
                Ok(mut dec) => {
                    dec.set_target(self.target.0, self.target.1);
                    dec.set_output_nv12(self.cpu_nv12);
                    dec.set_fps_cap(self.max_fps, self.speed);
                    if self.video_memory_refused {
                        dec.refuse_video_memory();
                    }
                    self.trace_fallback(prev_name, spare.label, self.attempts.last());
                    self.decoder = Some(dec);
                    self.demux.rewind()?;
                    self.ready.clear();
                    self.flushed = false;
                    self.new_pass();
                    return Ok(());
                }
                Err(e) => {
                    self.attempts.push(format!("{}: {e}", spare.label));
                }
            }
        }
        Err(self.attempts.join("; "))
    }

    /// The file is read from its start again.
    fn new_pass(&mut self) {
        (self.packets, self.frames) = (0, 0);
        (self.first_pts, self.last_pts) = (None, None);
        self.seen_end = Duration::ZERO;
        self.cut = None;
    }

    pub fn info(&self) -> &VideoInfo {
        self.demux.info()
    }

    pub fn looped(&self) -> bool {
        self.looped
    }

    pub fn frames_emitted(&self) -> u32 {
        self.frames
    }

    pub fn decoder_name(&self) -> &'static str {
        self.decoder.as_deref().map_or("none", Decoder::name)
    }

    pub fn set_target(&mut self, width: u32, height: u32) {
        self.target = (width, height);
        if let Some(dec) = &mut self.decoder {
            dec.set_target(width, height);
        }
    }

    pub fn set_fps_cap(&mut self, max_fps: u16, speed: f64) {
        self.max_fps = max_fps;
        self.speed = crate::config::sanitize_speed(speed);
        if let Some(dec) = &mut self.decoder {
            dec.set_fps_cap(self.max_fps, self.speed);
        }
    }

    pub fn decoder_handles_fps_cap(&self) -> bool {
        self.decoder
            .as_deref()
            .is_some_and(Decoder::handles_fps_cap)
    }

    pub fn idle(&mut self) {
        self.packet.data = Vec::new();
        self.demux.idle();
        if let Some(dec) = &mut self.decoder {
            dec.idle();
        }
        self.collect_evicted();
    }

    pub fn refuse_video_memory(&mut self) {
        self.video_memory_refused = true;
        if let Some(dec) = &mut self.decoder {
            dec.refuse_video_memory();
        }
        // what is already decoded that way is of no use either
        self.ready.retain(|f| matches!(f.data, FrameData::Cpu(_)));
        self.collect_evicted();
    }

    pub fn refuse_cpu_nv12(&mut self) {
        self.cpu_nv12 = false;
        if let Some(dec) = &mut self.decoder {
            dec.refuse_cpu_nv12();
        }
        self.ready.retain(|f| {
            !matches!(
                &f.data,
                FrameData::Cpu(c) if matches!(c.format, CpuFormat::Nv12 { .. })
            )
        });
    }

    pub fn take_evicted_buffers(&mut self) -> Vec<u64> {
        self.collect_evicted();
        std::mem::take(&mut self.evicted)
    }

    /// Rewind and switch to CPU pixel output (used to snapshot a 1-frame non-looped GPU
    /// cover into system memory before dropping the GPU decoder on `End`).
    pub fn restart_for_cpu(&mut self) -> PipeResult<()> {
        self.refuse_video_memory();
        self.unfreeze_single_frame()
    }

    /// Rewind and reset a frozen 1-frame looped pipeline so frame 0 can be decoded again
    /// (for example after target size or output format changes).
    pub fn unfreeze_single_frame(&mut self) -> PipeResult<()> {
        self.demux.rewind()?;
        if let Some(dec) = &mut self.decoder {
            dec.reset();
        }
        self.ready.clear();
        self.flushed = false;
        self.new_pass();
        self.collect_evicted();
        Ok(())
    }

    fn account_pts(&mut self, raw_pts: Duration) -> Duration {
        self.produced = true;
        self.attempts.clear();
        self.frames = self.frames.saturating_add(1);
        if let Some(gap) = self.last_pts.and_then(|p| raw_pts.checked_sub(p))
            && !gap.is_zero()
        {
            self.gap = gap;
        }
        self.first_pts = Some(self.first_pts.map_or(raw_pts, |p| p.min(raw_pts)));
        self.last_pts = Some(raw_pts);
        // timestamps come from the file: adding them up must not panic on any
        self.seen_end = self.seen_end.max(raw_pts.saturating_add(self.gap));
        raw_pts.saturating_add(self.loop_offset)
    }

    fn finish_frame(&mut self, mut f: DecodedFrame) -> DecodedFrame {
        f.pts = self.account_pts(f.pts);
        f
    }

    fn absorb_skipped(&mut self) {
        let Some((count, max_raw_pts)) =
            self.decoder.as_deref_mut().and_then(Decoder::take_skipped)
        else {
            return;
        };
        if count == 0 {
            return;
        }
        self.produced = true;
        self.attempts.clear();
        self.frames = self.frames.saturating_add(count);
        if let Some(span) = self.last_pts.and_then(|p| max_raw_pts.checked_sub(p)) {
            let step = span / count;
            if !step.is_zero() {
                self.gap = step;
            }
        }
        self.first_pts = Some(self.first_pts.map_or(max_raw_pts, |p| p.min(max_raw_pts)));
        self.last_pts = Some(self.last_pts.map_or(max_raw_pts, |p| p.max(max_raw_pts)));
        self.seen_end = self.seen_end.max(max_raw_pts.saturating_add(self.gap));
    }

    /// Discard one oldest pace-before-convert picture queued in the GPU DPB without
    /// allocating an output ring buffer or running GPU conversion/copy shaders. Still
    /// advances PTS and loop accounting so loop duration stays exact.
    pub fn drop_ready(&mut self) -> PipeResult<Option<Duration>> {
        if let Some(f) = self.ready.pop_front() {
            return Ok(Some(self.account_pts(f.pts)));
        }
        let Some(dec) = self.decoder.as_mut() else {
            return Err("decoder closed".into());
        };
        let queued_pts = dec.peek_ready_pts();
        let res = dec.drop_ready();
        self.collect_evicted();
        match res {
            Ok(_) => Ok(queued_pts.map(|raw_pts| self.account_pts(raw_pts))),
            Err(e) => {
                self.fall_back(e)?;
                Ok(None)
            }
        }
    }

    /// Convert one oldest pace-before-convert picture queued in the GPU DPB into a
    /// [`ReadyFrame`]. When a queued DPB picture is skipped as a duplicate
    /// (`convert_ready` returns `Ok(false)`), loop and PTS accounting still advance so
    /// the caller's frame gap and loop wrap stay exact.
    pub fn finish_ready(&mut self) -> PipeResult<ReadyFrame> {
        if let Some(f) = self.ready.pop_front() {
            return Ok(ReadyFrame::Frame(self.finish_frame(f)));
        }
        let Some(dec) = self.decoder.as_mut() else {
            return Err("decoder closed".into());
        };
        let queued_pts = dec.peek_ready_pts();
        let res = dec.convert_ready(&mut self.ready);
        self.collect_evicted();
        match res {
            Ok(true) => Ok(self.ready.pop_front().map_or(ReadyFrame::Empty, |f| {
                ReadyFrame::Frame(self.finish_frame(f))
            })),
            Ok(false) => {
                if let Some(raw_pts) = queued_pts {
                    let pts = self.account_pts(raw_pts);
                    Ok(ReadyFrame::Duplicate { pts })
                } else {
                    Ok(ReadyFrame::Empty)
                }
            }
            Err(e) => {
                self.fall_back(e)?;
                Ok(ReadyFrame::Empty)
            }
        }
    }

    pub fn next_frame(&mut self) -> PipeResult<Next> {
        let cancel = AtomicBool::new(false);
        self.next_frame_cancellable(&cancel)
    }

    pub fn next_frame_cancellable(&mut self, cancel: &AtomicBool) -> PipeResult<Next> {
        loop {
            match self.next_step_cancellable(cancel)? {
                Step::Frame(f) => return Ok(Next::Frame(f)),
                Step::Ready { .. } => {
                    if let ReadyFrame::Frame(f) = self.finish_ready()? {
                        return Ok(Next::Frame(f));
                    }
                }
                Step::Frozen { .. } => self.unfreeze_single_frame()?,
                Step::End | Step::Cancelled => return Ok(Next::End),
            }
        }
    }

    pub fn next_step_cancellable(&mut self, cancel: &AtomicBool) -> PipeResult<Step> {
        loop {
            if cancel.load(Ordering::Relaxed) {
                return Ok(Step::Cancelled);
            }
            match self.next_step_once(cancel) {
                Err(e) => self.fall_back(e)?,
                next => return next,
            }
        }
    }

    fn next_step_once(&mut self, cancel: &AtomicBool) -> PipeResult<Step> {
        // guard: a broken file must not spin the thread forever
        for _ in 0..4096 {
            if cancel.load(Ordering::Relaxed) {
                return Ok(Step::Cancelled);
            }
            if let Some(f) = self.ready.pop_front() {
                return Ok(Step::Frame(self.finish_frame(f)));
            }
            self.absorb_skipped();
            if let Some(raw_pts) = self.decoder.as_deref().and_then(Decoder::peek_ready_pts) {
                return Ok(Step::Ready {
                    pts: raw_pts.saturating_add(self.loop_offset),
                });
            }
            if self.flushed {
                // Not a single frame out of what could be read: what stopped the reading is
                // the error, the next pass would only stop at the same place.
                if self.first_pts.is_none()
                    && let Some(reason) = self.cut.take()
                {
                    return Err(reason);
                }
                if !self.looped {
                    return Ok(Step::End);
                }
                // The container's duration may be missing (a WebM written to a pipe) or
                // shorter than the frames reach: the next pass must start after the last
                // frame of this one, or its frames are all in the past and get dropped.
                // Both are where the pass ends, not how long it is: a file cut with its
                // timestamps kept starts minutes in, and ffmpeg writes a Matroska file's
                // duration as its last timestamp (600 s..610 s says 610 s). It may also
                // reach past the video: the end of a Matroska file's longer audio, of a file
                // cut short. The video would stand still there on every pass, so where the
                // video's frames end by their own durations wins, if the container has them
                // (they also keep a last frame meant to stay up longer, a GIF's final pause).
                // Without them the frames alone tell where the pass ends when the duration
                // may be another track's or the file was cut short.
                // A pass of a single frame is a still: the next one shows the same picture,
                // so how long it is shows nowhere, only what it costs (the whole file read
                // again, the frame decoded and handed out again). It lasts as long as the
                // file says then, whatever track that is of, the way a picture with a song
                // under it plays once per song.
                let file = self.demux.info().duration;
                let frames_end = self.demux.frames_end();
                let end = if self.frames == 1 {
                    frames_end.max(file)
                } else {
                    frames_end.or(file.filter(|_| {
                        self.cut.is_none() && !self.demux.duration_may_be_another_tracks()
                    }))
                }
                .unwrap_or(Duration::ZERO);
                let length = end
                    .max(self.seen_end)
                    .saturating_sub(self.first_pts.unwrap_or_default());
                let next_offset = self.loop_offset.saturating_add(length.max(SHORTEST_PASS));
                if self.frames == 1 {
                    let next_pts = self
                        .first_pts
                        .unwrap_or_default()
                        .saturating_add(next_offset);
                    self.loop_offset = next_offset;
                    return Ok(Step::Frozen { next_pts });
                }
                self.loop_offset = next_offset;
                self.new_pass();
                self.demux.rewind()?;
                if let Some(dec) = &mut self.decoder {
                    dec.reset();
                }
                self.collect_evicted();
                self.flushed = false;
                continue;
            }
            let has_packet = match self.demux.next_packet_into(&mut self.packet) {
                // a file cut short (a recording that crashed) ends where it can't be read
                // any further, as long as it had something before that
                Err(e) if self.packets > 0 => {
                    self.cut = Some(e);
                    false
                }
                other => other?,
            };
            let Some(dec) = self.decoder.as_mut() else {
                return Err("decoder closed".into());
            };
            if has_packet {
                self.packets += 1;
                dec.decode_into(&self.packet, &mut self.ready)?;
            } else {
                dec.flush_into(&mut self.ready)?;
                self.flushed = true;
            }
        }
        Err(format!("{} produces no frames", self.decoder_name()))
    }
}

#[cfg(test)]
pub(crate) mod testing {
    //! Synthetic demuxer and decoder: N frames spaced by `step`, each a 1x1 BGRA
    //! holding the frame number. Enough to test looping, the clock and the thread.
    use super::*;
    use crate::frame::CpuFrame;

    pub struct FakeDemux {
        info: VideoInfo,
        pub frames: u32,
        pub step: Duration,
        pos: u32,
    }

    impl FakeDemux {
        pub fn new(frames: u32, step: Duration) -> Self {
            let info = VideoInfo {
                width: 1,
                height: 1,
                duration: Some(step * frames),
                codec: Codec::Av1,
            };
            Self {
                info,
                frames,
                step,
                pos: 0,
            }
        }
    }

    impl Demuxer for FakeDemux {
        fn info(&self) -> &VideoInfo {
            &self.info
        }
        fn next_packet(&mut self) -> PipeResult<Option<Packet>> {
            if self.pos >= self.frames {
                return Ok(None);
            }
            let p = Packet {
                pts: self.step * self.pos,
                keyframe: self.pos == 0,
                data: vec![self.pos as u8],
            };
            self.pos += 1;
            Ok(Some(p))
        }
        fn rewind(&mut self) -> PipeResult<()> {
            self.pos = 0;
            Ok(())
        }
    }

    /// The video of a file that may have more tracks: `frames` spaced by `step`, the
    /// container's `duration` (the file's), where the frames `end` by their own durations
    /// if the container gives them, and whether there are `others`.
    pub struct Tracks {
        inner: FakeDemux,
        info: VideoInfo,
        end: Option<Duration>,
        others: bool,
    }

    impl Tracks {
        pub fn new(
            frames: u32,
            step: Duration,
            duration: Duration,
            end: Option<Duration>,
            others: bool,
        ) -> Self {
            let inner = FakeDemux::new(frames, step);
            let info = VideoInfo {
                duration: Some(duration),
                ..inner.info.clone()
            };
            Self {
                inner,
                info,
                end,
                others,
            }
        }
    }

    impl Demuxer for Tracks {
        fn info(&self) -> &VideoInfo {
            &self.info
        }
        fn next_packet(&mut self) -> PipeResult<Option<Packet>> {
            self.inner.next_packet()
        }
        fn rewind(&mut self) -> PipeResult<()> {
            self.inner.rewind()
        }
        fn frames_end(&self) -> Option<Duration> {
            self.end
        }
        fn duration_may_be_another_tracks(&self) -> bool {
            self.others
        }
    }

    /// Holds one frame back (like real decoders with latency) to exercise flush.
    /// A frame's alpha is the target width it was decoded for (255 without one).
    #[derive(Default)]
    pub struct FakeDecoder {
        held: Option<Packet>,
        target: Option<u8>,
        /// told to hand out pixels only: from then on the frames' red is 0
        refused: bool,
    }

    fn out(p: Packet, target: Option<u8>, refused: bool) -> DecodedFrame {
        let px = p.data[0];
        let a = target.unwrap_or(255);
        let r = if refused { 0 } else { px };
        DecodedFrame {
            pts: p.pts,
            data: FrameData::Cpu(CpuFrame::from_bgra(1, 1, vec![px, px, r, a].into())),
        }
    }

    impl Decoder for FakeDecoder {
        fn name(&self) -> &'static str {
            "fake"
        }
        fn decode(&mut self, packet: &Packet) -> PipeResult<Vec<DecodedFrame>> {
            let (target, refused) = (self.target, self.refused);
            Ok(self
                .held
                .replace(packet.clone())
                .map(|p| out(p, target, refused))
                .into_iter()
                .collect())
        }
        fn flush(&mut self) -> PipeResult<Vec<DecodedFrame>> {
            let (target, refused) = (self.target, self.refused);
            Ok(self
                .held
                .take()
                .map(|p| out(p, target, refused))
                .into_iter()
                .collect())
        }
        fn reset(&mut self) {
            self.held = None;
        }
        fn set_target(&mut self, width: u32, _height: u32) {
            self.target = u8::try_from(width).ok().filter(|w| *w > 0);
        }
        fn refuse_video_memory(&mut self) {
            self.refused = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::testing::*;
    use super::*;

    fn pts(n: Next) -> Option<Duration> {
        match n {
            Next::Frame(f) => Some(f.pts),
            Next::End => None,
        }
    }

    /// A demuxer without a duration whose file can't be read past `good` packets.
    struct Cut {
        inner: FakeDemux,
        info: VideoInfo,
        good: u32,
        read: u32,
    }

    impl Cut {
        fn new(frames: u32, good: u32) -> Self {
            let inner = FakeDemux::new(frames, Duration::from_millis(40));
            let info = VideoInfo {
                duration: None,
                ..inner.info().clone()
            };
            Self {
                inner,
                info,
                good,
                read: 0,
            }
        }
    }

    impl Demuxer for Cut {
        fn info(&self) -> &VideoInfo {
            &self.info
        }
        fn next_packet(&mut self) -> PipeResult<Option<Packet>> {
            if self.read >= self.good {
                return Err("read past the end".into());
            }
            self.read += 1;
            self.inner.next_packet()
        }
        fn rewind(&mut self) -> PipeResult<()> {
            self.read = 0;
            self.inner.rewind()
        }
    }

    #[test]
    fn loops_by_its_frames_when_the_container_has_no_duration() {
        let ms = Duration::from_millis;
        let mut p = Pipeline::new(
            Box::new(Cut::new(3, 100)),
            Box::new(FakeDecoder::default()),
            true,
        );
        let got: Vec<_> = (0..7)
            .map(|_| pts(p.next_frame().unwrap()).unwrap())
            .collect();
        let want = [0, 40, 80, 120, 160, 200, 240].map(ms);
        assert_eq!(got, want, "each pass starts a frame after the last one");
    }

    /// Timestamps from `start` on, as in a WebM cut with its timestamps kept (-copyts).
    struct Late {
        inner: FakeDemux,
        info: VideoInfo,
        start: Duration,
    }

    impl Demuxer for Late {
        fn info(&self) -> &VideoInfo {
            &self.info
        }
        fn next_packet(&mut self) -> PipeResult<Option<Packet>> {
            let start = self.start;
            Ok(self.inner.next_packet()?.map(|p| Packet {
                pts: p.pts + start,
                ..p
            }))
        }
        fn rewind(&mut self) -> PipeResult<()> {
            self.inner.rewind()
        }
    }

    #[test]
    fn a_loop_of_a_video_that_starts_late_has_no_pause() {
        let ms = Duration::from_millis;
        let start = Duration::from_secs(600);
        // the container's duration as ffmpeg writes it (where the file ends), as a length,
        // and none at all
        for duration in [Some(start + ms(80)), Some(ms(80)), None] {
            let inner = FakeDemux::new(2, ms(40));
            let info = VideoInfo {
                duration,
                ..inner.info().clone()
            };
            let mut p = Pipeline::new(
                Box::new(Late { inner, info, start }),
                Box::new(FakeDecoder::default()),
                true,
            );
            let got: Vec<_> = (0..5)
                .map(|_| pts(p.next_frame().unwrap()).unwrap() - start)
                .collect();
            assert_eq!(got, [0, 40, 80, 120, 160].map(ms), "duration {duration:?}");
        }
    }

    #[test]
    fn a_file_cut_short_ends_where_it_stops() {
        let ms = Duration::from_millis;
        // the container doesn't say how long it is, or says how long it was before the cut
        // (its header is whole, 400 ms of frames): either way the loop goes on right after
        // the frames that are left, not after a pause where the rest used to be
        for duration in [None, Some(ms(400))] {
            let mut cut = Cut::new(10, 2);
            cut.info.duration = duration;
            let mut p = Pipeline::new(Box::new(cut), Box::new(FakeDecoder::default()), true);
            let got: Vec<_> = (0..4)
                .map(|_| pts(p.next_frame().unwrap()).unwrap())
                .collect();
            assert_eq!(
                got,
                [0, 40, 80, 120].map(ms),
                "two frames, then again ({duration:?})"
            );
        }

        // nothing readable at all is still an error
        let mut p = Pipeline::new(
            Box::new(Cut::new(10, 0)),
            Box::new(FakeDecoder::default()),
            true,
        );
        assert!(p.next_frame().is_err());
    }

    /// Takes packets and never has a picture.
    struct Swallows;
    impl Decoder for Swallows {
        fn name(&self) -> &'static str {
            "swallows"
        }
        fn decode(&mut self, _: &Packet) -> PipeResult<Vec<DecodedFrame>> {
            Ok(Vec::new())
        }
        fn flush(&mut self) -> PipeResult<Vec<DecodedFrame>> {
            Ok(Vec::new())
        }
        fn reset(&mut self) {}
    }

    #[test]
    fn a_file_cut_short_before_its_first_frame_says_so() {
        // what could be read gave no picture: the error is the file's, not a decoder
        // that "produces no frames" after reading the file over and over
        for looped in [true, false] {
            let mut p = Pipeline::new(Box::new(Cut::new(10, 1)), Box::new(Swallows), looped);
            assert_eq!(
                p.next_frame().err().as_deref(),
                Some("read past the end"),
                "looped: {looped}"
            );
        }
    }

    #[test]
    fn a_loop_goes_on_where_the_video_ends() {
        let ms = Duration::from_millis;
        // (frames 100 ms apart, the container's duration, where the video's frames end by
        // their own durations, other tracks, where the next pass starts)
        let files = [
            // ten frames, and audio that runs on for two more seconds: no pause for it
            (10, ms(3008), Some(ms(1000)), true, ms(1000)),
            // and so without the frames' durations: the frames alone say where they end
            (10, ms(3008), None, true, ms(1000)),
            // three frames, the last one staying up for two seconds (a GIF's final pause,
            // as ffmpeg writes it into a WebM): kept
            (3, ms(2200), Some(ms(2200)), false, ms(2200)),
            // and so without the frames' durations: the duration is the video's alone
            (3, ms(2200), None, false, ms(2200)),
            // a single picture with a minute of a song under it: the same picture again
            // every frame would only cost, it comes again once per song
            (1, ms(60008), Some(ms(40)), true, ms(60008)),
            (1, ms(60008), None, true, ms(60008)),
            (1, ms(60008), Some(ms(40)), false, ms(60008)),
            // or its own duration is longer than the file says
            (1, ms(30), Some(ms(40)), true, ms(40)),
        ];
        for (frames, duration, end, others, next) in files {
            let mut p = Pipeline::new(
                Box::new(Tracks::new(frames, ms(100), duration, end, others)),
                Box::new(FakeDecoder::default()),
                true,
            );
            let got: Vec<_> = (0..=frames)
                .map(|_| pts(p.next_frame().unwrap()).unwrap())
                .collect();
            assert_eq!(
                got[frames as usize], next,
                "{frames} frames, {end:?}, other tracks: {others}: {got:?}"
            );
        }
    }

    #[test]
    fn timestamps_at_the_end_of_time_do_not_panic() {
        let ms = Duration::from_millis;
        let inner = FakeDemux::new(2, ms(40));
        let info = inner.info().clone();
        // the second frame's end is past what a Duration holds, and so is every pass after
        let start = Duration::MAX - ms(50);
        let mut p = Pipeline::new(
            Box::new(Late { inner, info, start }),
            Box::new(FakeDecoder::default()),
            true,
        );
        for _ in 0..6 {
            assert!(pts(p.next_frame().unwrap()).is_some());
        }
    }

    /// A decoder that opened fine and then can't take the stream.
    struct Refuses;
    impl Decoder for Refuses {
        fn name(&self) -> &'static str {
            "refuses"
        }
        fn decode(&mut self, _: &Packet) -> PipeResult<Vec<DecodedFrame>> {
            Err("10-bit".into())
        }
        fn flush(&mut self) -> PipeResult<Vec<DecodedFrame>> {
            Ok(Vec::new())
        }
        fn reset(&mut self) {}
    }

    #[test]
    fn starts_over_on_the_spare_decoder_when_the_first_one_fails() {
        let demux = || Box::new(FakeDemux::new(3, Duration::from_millis(40)));
        let mut p = Pipeline::new(demux(), Box::new(Refuses), false)
            .with_spare(|_| Ok(Box::new(FakeDecoder::default())));
        p.set_target(7, 7);
        match p.next_frame().unwrap() {
            Next::Frame(f) => {
                assert_eq!(f.pts, Duration::ZERO, "from the first frame");
                let FrameData::Cpu(cpu) = f.data else {
                    panic!("pixels expected")
                };
                assert_eq!(cpu.pixels[3], 7, "the spare knows the size too");
            }
            Next::End => panic!("a frame expected"),
        }
        assert_eq!(p.decoder_name(), "fake");

        // without a spare the error is the decoder's
        let mut p = Pipeline::new(demux(), Box::new(Refuses), false);
        assert_eq!(p.next_frame().err().as_deref(), Some("10-bit"));
        // and when the spare can't be opened either, both reasons are given
        let mut p = Pipeline::new(demux(), Box::new(Refuses), false)
            .with_spare(|_| Err("no libvpx".into()));
        assert_eq!(
            p.next_frame().err().as_deref(),
            Some("10-bit; CPU: no libvpx")
        );
    }

    #[test]
    fn cascades_through_multiple_spares_until_one_decodes() {
        let demux = || Box::new(FakeDemux::new(3, Duration::from_millis(40)));
        // First decoder refuses packet 0 -> spare 1 fails to open -> spare 2 opens and
        // refuses packet 0 -> spare 3 succeeds!
        let mut p = Pipeline::new(demux(), Box::new(Refuses), false).with_spares([
            Spare::new("VA-API", |_| Err("no vaapi".into())),
            Spare::new("NVDEC", |_| Ok(Box::new(Refuses))),
            Spare::new("CPU", |_| Ok(Box::new(FakeDecoder::default()))),
        ]);
        p.set_target(9, 9);
        match p.next_frame().unwrap() {
            Next::Frame(f) => {
                assert_eq!(f.pts, Duration::ZERO);
                let FrameData::Cpu(cpu) = f.data else {
                    panic!("pixels expected")
                };
                assert_eq!(cpu.pixels[3], 9);
            }
            Next::End => panic!("a frame expected"),
        }
        assert_eq!(p.decoder_name(), "fake");

        // When every spare fails to open, every reason is reported in order.
        let mut p = Pipeline::new(demux(), Box::new(Refuses), false).with_spares([
            Spare::new("VA-API", |_| Err("no libva".into())),
            Spare::new("CPU", |_| Err("no openh264".into())),
        ]);
        assert_eq!(
            p.next_frame().err().as_deref(),
            Some("10-bit; VA-API: no libva; CPU: no openh264")
        );
    }

    #[test]
    fn plays_all_frames_then_ends() {
        let step = Duration::from_millis(40);
        let mut p = Pipeline::new(
            Box::new(FakeDemux::new(3, step)),
            Box::new(FakeDecoder::default()),
            false,
        );
        let got: Vec<_> = std::iter::from_fn(|| pts(p.next_frame().unwrap())).collect();
        assert_eq!(got, vec![Duration::ZERO, step, step * 2]);
    }

    #[test]
    fn loop_keeps_time_monotonic() {
        let step = Duration::from_millis(40);
        let mut p = Pipeline::new(
            Box::new(FakeDemux::new(2, step)),
            Box::new(FakeDecoder::default()),
            true,
        );
        let got: Vec<_> = (0..5)
            .map(|_| pts(p.next_frame().unwrap()).unwrap())
            .collect();
        assert_eq!(
            got,
            vec![Duration::ZERO, step, step * 2, step * 3, step * 4]
        );
    }

    #[test]
    fn fall_back_drops_failed_decoder_before_opening_spare_and_preserves_attempts() {
        use std::sync::{Arc, Mutex};

        let events: Arc<Mutex<Vec<&'static str>>> = Arc::new(Mutex::new(Vec::new()));
        struct TrackedRefuses {
            reason: &'static str,
            tag: &'static str,
            events: Arc<Mutex<Vec<&'static str>>>,
        }
        impl Drop for TrackedRefuses {
            fn drop(&mut self) {
                self.events.lock().unwrap().push(self.tag);
            }
        }
        impl Decoder for TrackedRefuses {
            fn name(&self) -> &'static str {
                "tracked-refuses"
            }
            fn decode(&mut self, _: &Packet) -> PipeResult<Vec<DecodedFrame>> {
                Err(self.reason.into())
            }
            fn flush(&mut self) -> PipeResult<Vec<DecodedFrame>> {
                Ok(Vec::new())
            }
            fn reset(&mut self) {}
        }

        let demux = || Box::new(FakeDemux::new(3, Duration::from_millis(40)));
        let ev1 = Arc::clone(&events);
        let ev2 = Arc::clone(&events);
        let mut p = Pipeline::new(
            demux(),
            Box::new(TrackedRefuses {
                reason: "vulkan: High 10 unsupported",
                tag: "drop-1",
                events: Arc::clone(&events),
            }),
            false,
        )
        .with_attempts(vec!["GPU VA-API: no device".into()])
        .with_spares([
            Spare::new("CPU openh264", move |_| {
                ev1.lock().unwrap().push("open-2");
                Ok(Box::new(TrackedRefuses {
                    reason: "openh264: state 0x10",
                    tag: "drop-2",
                    events: ev2,
                }))
            }),
            Spare::new("CPU fallback", |_| Err("missing".into())),
        ]);

        let err = p.next_frame().err().unwrap();
        assert_eq!(
            err,
            "GPU VA-API: no device; vulkan: High 10 unsupported; openh264: state 0x10; CPU fallback: missing"
        );
        // Decoder 1 MUST be dropped before spare 2 opens!
        let log = events.lock().unwrap().clone();
        assert_eq!(log, vec!["drop-1", "open-2", "drop-2"]);
    }

    #[test]
    fn pace_before_convert_and_cancellation() {
        struct PacedDecoder {
            queued: VecDeque<Packet>,
            converted: u32,
        }
        impl Decoder for PacedDecoder {
            fn name(&self) -> &'static str {
                "paced"
            }
            fn decode(&mut self, packet: &Packet) -> PipeResult<Vec<DecodedFrame>> {
                self.queued.push_back(packet.clone());
                Ok(Vec::new())
            }
            fn flush(&mut self) -> PipeResult<Vec<DecodedFrame>> {
                Ok(Vec::new())
            }
            fn reset(&mut self) {
                self.queued.clear();
            }
            fn peek_ready_pts(&self) -> Option<Duration> {
                self.queued.front().map(|p| p.pts)
            }
            fn convert_ready(&mut self, out: &mut VecDeque<DecodedFrame>) -> PipeResult<bool> {
                let Some(p) = self.queued.pop_front() else {
                    return Ok(false);
                };
                self.converted += 1;
                out.push_back(DecodedFrame {
                    pts: p.pts,
                    data: FrameData::Cpu(crate::frame::CpuFrame::from_bgra(
                        1,
                        1,
                        vec![p.data[0], 0, 0, 255].into(),
                    )),
                });
                Ok(true)
            }
        }

        let step = Duration::from_millis(40);
        let cancel = AtomicBool::new(false);
        let mut p = Pipeline::new(
            Box::new(FakeDemux::new(2, step)),
            Box::new(PacedDecoder {
                queued: VecDeque::new(),
                converted: 0,
            }),
            false,
        );
        match p.next_step_cancellable(&cancel).unwrap() {
            Step::Ready { pts } => assert_eq!(pts, Duration::ZERO),
            _ => panic!("expected Step::Ready"),
        }
        let ReadyFrame::Frame(f) = p.finish_ready().unwrap() else {
            panic!("expected converted frame");
        };
        assert_eq!(f.pts, Duration::ZERO);

        cancel.store(true, Ordering::Relaxed);
        assert!(matches!(
            p.next_step_cancellable(&cancel).unwrap(),
            Step::Cancelled
        ));
    }

    #[test]
    fn pace_before_convert_duplicate_skip_advances_loop_accounting() {
        struct PacedHoldDecoder {
            queued: VecDeque<Packet>,
        }
        impl Decoder for PacedHoldDecoder {
            fn name(&self) -> &'static str {
                "paced-hold"
            }
            fn decode(&mut self, packet: &Packet) -> PipeResult<Vec<DecodedFrame>> {
                self.queued.push_back(packet.clone());
                Ok(Vec::new())
            }
            fn flush(&mut self) -> PipeResult<Vec<DecodedFrame>> {
                Ok(Vec::new())
            }
            fn reset(&mut self) {
                self.queued.clear();
            }
            fn peek_ready_pts(&self) -> Option<Duration> {
                self.queued.front().map(|p| p.pts)
            }
            fn convert_ready(&mut self, out: &mut VecDeque<DecodedFrame>) -> PipeResult<bool> {
                let Some(p) = self.queued.pop_front() else {
                    return Ok(false);
                };
                // Simulate show_existing_frame duplicate skips on packets 1 and 2.
                if p.data[0] > 0 {
                    return Ok(false);
                }
                out.push_back(DecodedFrame {
                    pts: p.pts,
                    data: FrameData::Cpu(crate::frame::CpuFrame::from_bgra(
                        1,
                        1,
                        vec![p.data[0], 0, 0, 255].into(),
                    )),
                });
                Ok(true)
            }
        }

        let step = Duration::from_millis(33);
        let mut demux = FakeDemux::new(3, step);
        // Piped WebM/MKV without container duration: loop length relies on `seen_end`.
        let mut info = demux.info().clone();
        info.duration = None;
        struct NoDur(FakeDemux, VideoInfo);
        impl Demuxer for NoDur {
            fn info(&self) -> &VideoInfo {
                &self.1
            }
            fn next_packet(&mut self) -> PipeResult<Option<Packet>> {
                self.0.next_packet()
            }
            fn rewind(&mut self) -> PipeResult<()> {
                self.0.rewind()
            }
        }
        demux.rewind().unwrap();
        let cancel = AtomicBool::new(false);
        let mut p = Pipeline::new(
            Box::new(NoDur(demux, info)),
            Box::new(PacedHoldDecoder {
                queued: VecDeque::new(),
            }),
            true,
        );

        // Pass 1: frame 0 emits, frames 1 and 2 are skipped duplicates.
        assert!(matches!(
            p.next_step_cancellable(&cancel).unwrap(),
            Step::Ready { pts } if pts == Duration::ZERO
        ));
        assert!(
            matches!(p.finish_ready().unwrap(), ReadyFrame::Frame(f) if f.pts == Duration::ZERO)
        );

        assert!(matches!(
            p.next_step_cancellable(&cancel).unwrap(),
            Step::Ready { pts } if pts == step
        ));
        assert!(matches!(
            p.finish_ready().unwrap(),
            ReadyFrame::Duplicate { pts } if pts == step
        ));

        assert!(matches!(
            p.next_step_cancellable(&cancel).unwrap(),
            Step::Ready { pts } if pts == step * 2
        ));
        assert!(matches!(
            p.finish_ready().unwrap(),
            ReadyFrame::Duplicate { pts } if pts == step * 2
        ));

        // Pass 2 must start at 3 * step (99 ms), NOT wrap early or freeze as 1-frame.
        match p.next_step_cancellable(&cancel).unwrap() {
            Step::Ready { pts } => assert_eq!(pts, step * 3),
            _ => panic!("expected pass 2 Step::Ready at 3 * step"),
        }
    }

    #[test]
    fn single_frame_loop_emits_frozen_until_unfrozen() {
        let step = Duration::from_millis(40);
        let cancel = AtomicBool::new(false);
        let mut p = Pipeline::new(
            Box::new(FakeDemux::new(1, step)),
            Box::new(FakeDecoder::default()),
            true,
        );
        match p.next_step_cancellable(&cancel).unwrap() {
            Step::Frame(f) => assert_eq!(f.pts, Duration::ZERO),
            _ => panic!("expected first frame"),
        }
        match p.next_step_cancellable(&cancel).unwrap() {
            Step::Frozen { next_pts } => assert_eq!(next_pts, step),
            _ => panic!("expected Step::Frozen after 1-frame pass"),
        }
        p.unfreeze_single_frame().unwrap();
        match p.next_step_cancellable(&cancel).unwrap() {
            Step::Frame(f) => assert_eq!(f.pts, step),
            _ => panic!("expected frame 0 again after unfreeze"),
        }
    }

    #[test]
    fn drop_ready_skips_convert_and_keeps_loop_duration_exact() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicU32;

        struct PacedDropDecoder {
            queued: VecDeque<Packet>,
            converts: Arc<AtomicU32>,
            drops: Arc<AtomicU32>,
        }
        impl Decoder for PacedDropDecoder {
            fn name(&self) -> &'static str {
                "paced-drop"
            }
            fn decode(&mut self, packet: &Packet) -> PipeResult<Vec<DecodedFrame>> {
                self.queued.push_back(packet.clone());
                Ok(Vec::new())
            }
            fn flush(&mut self) -> PipeResult<Vec<DecodedFrame>> {
                Ok(Vec::new())
            }
            fn reset(&mut self) {
                self.queued.clear();
            }
            fn peek_ready_pts(&self) -> Option<Duration> {
                self.queued.front().map(|p| p.pts)
            }
            fn convert_ready(&mut self, out: &mut VecDeque<DecodedFrame>) -> PipeResult<bool> {
                let Some(p) = self.queued.pop_front() else {
                    return Ok(false);
                };
                self.converts.fetch_add(1, Ordering::SeqCst);
                out.push_back(DecodedFrame {
                    pts: p.pts,
                    data: FrameData::Cpu(crate::frame::CpuFrame::from_bgra(
                        1,
                        1,
                        vec![p.data[0], 0, 0, 255].into(),
                    )),
                });
                Ok(true)
            }
            fn drop_ready(&mut self) -> PipeResult<bool> {
                if self.queued.pop_front().is_some() {
                    self.drops.fetch_add(1, Ordering::SeqCst);
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
        }

        let converts = Arc::new(AtomicU32::new(0));
        let drops = Arc::new(AtomicU32::new(0));
        // Piped clip without container duration (4 frames at 0, 40, 80, 120 ms -> 160 ms loop).
        let mut p = Pipeline::new(
            Box::new(Cut::new(4, 100)),
            Box::new(PacedDropDecoder {
                queued: VecDeque::new(),
                converts: Arc::clone(&converts),
                drops: Arc::clone(&drops),
            }),
            true,
        );
        let cancel = AtomicBool::new(false);
        let step_cut = Duration::from_millis(40);
        // Pass 1: convert 0, drop 1, convert 2, drop 3.
        for idx in 0..4u32 {
            let expected = step_cut * idx;
            assert!(matches!(
                p.next_step_cancellable(&cancel).unwrap(),
                Step::Ready { pts } if pts == expected
            ));
            if idx % 2 == 0 {
                assert!(matches!(
                    p.finish_ready().unwrap(),
                    ReadyFrame::Frame(f) if f.pts == expected
                ));
            } else {
                assert_eq!(p.drop_ready().unwrap(), Some(expected));
            }
        }
        assert_eq!(converts.load(Ordering::SeqCst), 2);
        assert_eq!(drops.load(Ordering::SeqCst), 2);
        // Pass 2 must start at 4 * 40 ms = 160 ms.
        assert!(matches!(
            p.next_step_cancellable(&cancel).unwrap(),
            Step::Ready { pts } if pts == step_cut * 4
        ));
    }

    #[test]
    fn absorb_skipped_cpu_frames_keeps_loop_length_and_forwards_fps_cap_to_spare() {
        struct GatedCpuDecoder {
            gate: crate::media::video::decode::CpuSkipGate,
        }
        impl Decoder for GatedCpuDecoder {
            fn name(&self) -> &'static str {
                "gated-cpu"
            }
            fn decode(&mut self, packet: &Packet) -> PipeResult<Vec<DecodedFrame>> {
                if !self.gate.allow(packet.pts) {
                    return Ok(Vec::new());
                }
                Ok(vec![DecodedFrame {
                    pts: packet.pts,
                    data: FrameData::Cpu(crate::frame::CpuFrame::from_bgra(
                        1,
                        1,
                        vec![packet.data[0], 0, 0, 255].into(),
                    )),
                }])
            }
            fn flush(&mut self) -> PipeResult<Vec<DecodedFrame>> {
                Ok(Vec::new())
            }
            fn reset(&mut self) {
                self.gate.reset();
            }
            fn set_fps_cap(&mut self, max_fps: u16, speed: f64) {
                self.gate.configure(max_fps, speed);
            }
            fn handles_fps_cap(&self) -> bool {
                true
            }
            fn take_skipped(&mut self) -> Option<(u32, Duration)> {
                self.gate.take_skipped()
            }
        }

        // Start on a refusing GPU decoder so fallback opens GatedCpuDecoder and forwards
        // `set_fps_cap(15, 1.0)` onto it.
        // Cut::new(4, 100) has no container duration, 4 frames at 0, 40, 80, 120 ms (25 fps).
        // Capping to 15 fps (66.7 ms min_gap) keeps 0 and 80 ms, skips 40 and 120 ms.
        let mut p =
            Pipeline::new(Box::new(Cut::new(4, 100)), Box::new(Refuses), true).with_spare(|_| {
                Ok(Box::new(GatedCpuDecoder {
                    gate: crate::media::video::decode::CpuSkipGate::default(),
                }))
            });
        p.set_fps_cap(15, 1.0);
        let ms = Duration::from_millis;
        let got: Vec<Duration> = (0..4)
            .map(|_| pts(p.next_frame().unwrap()).unwrap())
            .collect();
        assert!(p.decoder_handles_fps_cap());
        // Pass 1 emits 0, 80 (skips 40, 120 -> seen_end = 160 ms); Pass 2 emits 160, 240.
        assert_eq!(got, [0, 80, 160, 240].map(ms));
    }
}
