//! GIF with correct frame compositing (disposal Keep / Background / Previous).
//! Frames are decoded once on open, and the canvas is built step by step: going
//! forward adds frames, going back (loop) starts over.
//!
//! The background is transparent, as in browsers (and the `image` crate): the
//! screen's background colour index is ignored. It often names the transparent
//! key colour, which must never be painted. Under the cover the shim draws black.

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use gif::{ColorOutput, DecodeOptions, DisposalMethod};

use super::video::yuv::{BgraScaleScratch, compute_out_size, scale_bgra_into};
use super::{Kind, MediaError, Source};
use crate::clock::{FpsGate, PlaybackClock};
use crate::frame::{CpuFrame, Frame, FrameData, MAX_FRAME_BYTES, alloc_arc_zeroed};

type Palette = [[u8; 4]; 256];

fn palette_to_bgra(rgb: &[u8]) -> Palette {
    let mut out = [[0u8; 4]; 256];
    for (dst, &[r, g, b]) in out.iter_mut().zip(rgb.as_chunks::<3>().0) {
        *dst = [b, g, r, 255];
    }
    out
}

struct GifFrame {
    dispose: DisposalMethod,
    left: u32,
    top: u32,
    width: u32,
    height: u32,
    transparent: Option<u8>,
    /// Local palette (pre-swizzled BGRA), if different from the global palette.
    palette: Option<Box<Palette>>,
    /// Indexed pixels (1 byte per pixel).
    indices: Vec<u8>,
}

pub struct GifSource {
    width: u32,
    height: u32,
    global_palette: Palette,
    frames: Vec<GifFrame>,
    /// Cumulative end time of each frame (parallel to `frames`).
    ends: Vec<Duration>,
    total: Duration,
    /// Native-resolution compositing canvas; empty (`Vec::new()`) for 1-frame GIFs.
    canvas: Vec<u8>,
    /// Allocated only while a `DisposalMethod::Previous` frame is active; shrunk when unused.
    backup: Vec<u8>,
    has_backup: bool,
    /// Two-slot output buffer pool: avoids allocating a new `Arc<[u8]>` on every frame.
    pool: Vec<Arc<[u8]>>,
    /// Requested bucketed output size (`canvas` stays native for multi-frame disposal).
    want_size: (u32, u32),
    /// Output size of the last emitted frame.
    last_size: (u32, u32),
    /// Reused scratch for downscaling oversized GIFs to `want_size`.
    scale_scratch: BgraScaleScratch,
    /// Index of the last composited frame; `None` means a clean canvas.
    shown: Option<usize>,
    clock: PlaybackClock,
    wall_origin: Option<Instant>,
    fps_gate: FpsGate,
    generation: u64,
    sent: Option<usize>,
}

/// The most a canvas may take (matches PNG / `MAX_FRAME_BYTES`); indexed frames + per-frame
/// metadata & local palettes cap at half that, and frame count is bounded against tiny-frame bombs.
const MAX_BYTES: u64 = MAX_FRAME_BYTES as u64;
const MAX_INDEXED_BYTES: u64 = MAX_BYTES / 2;
const MAX_FRAMES: usize = 10_000;

fn blit_frame_into(
    f: &GifFrame,
    global_palette: &Palette,
    canvas_w: u32,
    canvas_h: u32,
    dst_canvas: &mut [u8],
) {
    let pal = f.palette.as_deref().unwrap_or(global_palette);
    let (left, top, fw) = (f.left, f.top, f.width);
    let trans = f.transparent;
    let max_y = f.height.min(canvas_h.saturating_sub(top));
    let max_x = fw.min(canvas_w.saturating_sub(left));
    if max_x == 0 || max_y == 0 {
        return;
    }
    for y in 0..max_y {
        let s_row = (y as usize).saturating_mul(fw as usize);
        let d_row = ((top + y) as usize)
            .saturating_mul(canvas_w as usize)
            .saturating_add(left as usize)
            .saturating_mul(4);
        let Some(src) = f.indices.get(s_row..s_row + max_x as usize) else {
            break;
        };
        let Some(dst) = dst_canvas.get_mut(d_row..d_row + max_x as usize * 4) else {
            break;
        };
        for (d, &idx) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src) {
            if Some(idx) == trans {
                continue; // transparent frame pixel: the canvas shows through
            }
            let px = pal[usize::from(idx)];
            if px[3] == 0 {
                continue;
            }
            *d = px;
        }
    }
}

impl GifSource {
    pub fn open(path: &Path, speed: f64, looped: bool, max_fps: u16) -> Result<Self, MediaError> {
        let err = |e: &dyn std::fmt::Display| MediaError::Open {
            path: path.display().to_string(),
            reason: e.to_string(),
        };

        let file = std::fs::File::open(path).map_err(|e| err(&e))?;
        let mut opts = DecodeOptions::new();
        opts.set_color_output(ColorOutput::Indexed);
        let mut dec = opts
            .read_info(std::io::BufReader::new(file))
            .map_err(|e| err(&e))?;

        let (width, height) = (u32::from(dec.width()), u32::from(dec.height()));
        if width == 0 || height == 0 {
            return Err(err(&"empty GIF"));
        }
        // The crate limits a frame's memory, not the canvas the file declares: 65535x65535
        // is 17 GB, and an allocation that fails takes the compositor down.
        let canvas_bytes = u64::from(width) * u64::from(height) * 4;
        if canvas_bytes > MAX_BYTES {
            return Err(err(&format_args!("{width}x{height} is too large")));
        }
        let px = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| err(&"GIF dimensions overflow"))?;
        let global_palette = dec
            .global_palette()
            .map(palette_to_bgra)
            .unwrap_or([[0; 4]; 256]);

        let frame_meta_bytes =
            (std::mem::size_of::<GifFrame>() + std::mem::size_of::<Duration>()) as u64;
        let palette_bytes = std::mem::size_of::<Palette>() as u64;

        let mut frames = Vec::new();
        let mut ends = Vec::new();
        let mut total = Duration::ZERO;
        let mut held = 0u64;
        while let Some(f) = dec.read_next_frame().map_err(|e| err(&e))? {
            if frames.len() >= MAX_FRAMES {
                return Err(err(&"GIF has too many frames"));
            }
            let pal_cost = if f.palette.is_some() {
                palette_bytes
            } else {
                0
            };
            held = held
                .saturating_add(f.buffer.len() as u64)
                .saturating_add(frame_meta_bytes)
                .saturating_add(pal_cost);
            if held > MAX_INDEXED_BYTES {
                return Err(err(&"too many large frames"));
            }
            // Delay is in centiseconds; browsers and the original plugin treat 0 and 1 as 10.
            let cs = if f.delay <= 1 { 10 } else { u64::from(f.delay) };
            let delay = super::ms(cs * 10);
            total = total.saturating_add(delay);
            ends.push(total);
            frames.push(GifFrame {
                dispose: f.dispose,
                left: u32::from(f.left),
                top: u32::from(f.top),
                width: u32::from(f.width),
                height: u32::from(f.height),
                transparent: f.transparent,
                palette: f.palette.as_deref().map(|p| Box::new(palette_to_bgra(p))),
                indices: f.buffer.to_vec(),
            });
        }
        if frames.is_empty() {
            return Err(err(&"GIF has no frames"));
        }

        // 1-frame GIFs never composite a second frame: skip keeping a persistent native canvas.
        let canvas = if frames.len() > 1 {
            vec![0; px * 4]
        } else {
            Vec::new()
        };
        let native = (width, height);
        Ok(Self {
            width,
            height,
            global_palette,
            frames,
            ends,
            total,
            canvas,
            backup: Vec::new(),
            has_backup: false,
            pool: Vec::with_capacity(2),
            want_size: native,
            last_size: native,
            scale_scratch: BgraScaleScratch::default(),
            shown: None,
            clock: PlaybackClock::new(speed, looped),
            wall_origin: None,
            fps_gate: FpsGate::new(max_fps),
            generation: 0,
            sent: None,
        })
    }

    fn wall_elapsed(&mut self, now: Instant) -> Duration {
        let origin = *self.wall_origin.get_or_insert(now);
        now.saturating_duration_since(origin)
    }

    fn clear_canvas(&mut self) {
        self.canvas.fill(0);
        self.shown = None;
        self.has_backup = false;
        self.release_backup();
    }

    fn release_backup(&mut self) {
        if !self.backup.is_empty() {
            self.backup = Vec::new();
        }
    }

    /// Which frame is visible at position `pos`.
    fn frame_at(&self, pos: Duration) -> usize {
        self.ends
            .partition_point(|&end| end <= pos)
            .min(self.frames.len() - 1)
    }

    /// Makes a rectangle of the canvas transparent.
    fn clear_rect(&mut self, left: u32, top: u32, w: u32, h: u32) {
        let x0 = left.min(self.width) as usize * 4;
        let x1 = left.saturating_add(w).min(self.width) as usize * 4;
        let y1 = top.saturating_add(h).min(self.height);
        for y in top.min(self.height)..y1 {
            let row = (y * self.width) as usize * 4;
            if let Some(slice) = self.canvas.get_mut(row + x0..row + x1) {
                slice.fill(0);
            }
        }
    }

    fn blit(&mut self, index: usize) {
        let f = &self.frames[index];
        blit_frame_into(
            f,
            &self.global_palette,
            self.width,
            self.height,
            &mut self.canvas,
        );
    }

    /// Dispose of the previous frame per its disposal method and composite the next one.
    fn step(&mut self) {
        let next = self.shown.map_or(0, |i| i + 1);
        if next >= self.frames.len() {
            return;
        }
        if let Some(prev) = self.shown {
            let f = &self.frames[prev];
            match f.dispose {
                DisposalMethod::Background => {
                    let (l, t, w, h) = (f.left, f.top, f.width, f.height);
                    self.clear_rect(l, t, w, h);
                }
                DisposalMethod::Previous => {
                    if self.has_backup {
                        std::mem::swap(&mut self.canvas, &mut self.backup);
                        self.has_backup = false;
                    }
                }
                DisposalMethod::Keep | DisposalMethod::Any => {}
            }
        }
        if self.frames[next].dispose == DisposalMethod::Previous {
            self.backup.resize(self.canvas.len(), 0);
            self.backup.copy_from_slice(&self.canvas);
            self.has_backup = true;
        } else if !self.has_backup {
            // Release backup memory immediately once the Previous frame has been disposed.
            self.release_backup();
        }
        self.blit(next);
        self.shown = Some(next);
    }

    fn show(&mut self, target: usize) {
        if self.frames.len() == 1 {
            self.shown = Some(0);
            return;
        }
        if self.shown == Some(target) {
            return;
        }
        if self.shown.is_some_and(|i| target < i) {
            self.clear_canvas();
        }
        // guard against infinite loops, as in the original
        for _ in 0..=self.frames.len() {
            if self.shown == Some(target) {
                break;
            }
            self.step();
        }
    }

    /// Renders a 1-frame GIF without keeping a persistent native canvas in RAM.
    fn render_single_frame(&mut self, out_size: (u32, u32)) -> Option<CpuFrame> {
        let (out_w, out_h) = out_size;
        let out_len = (out_w as usize)
            .checked_mul(out_h as usize)?
            .checked_mul(4)?;
        let mut buf = alloc_arc_zeroed(out_len)?;
        let dst = Arc::get_mut(&mut buf)?;
        if out_size == (self.width, self.height) {
            blit_frame_into(
                &self.frames[0],
                &self.global_palette,
                self.width,
                self.height,
                dst,
            );
        } else {
            let native_len = (self.width as usize)
                .checked_mul(self.height as usize)?
                .checked_mul(4)?;
            let mut tmp = vec![0u8; native_len];
            blit_frame_into(
                &self.frames[0],
                &self.global_palette,
                self.width,
                self.height,
                &mut tmp,
            );
            scale_bgra_into(
                &tmp,
                (self.width, self.height),
                out_size,
                &mut self.scale_scratch,
                dst,
            );
            // Drop temporary scaling buffers right away for a static 1-frame GIF.
            self.scale_scratch.clear();
        }
        Some(CpuFrame::from_bgra(out_w, out_h, buf))
    }

    #[cfg(test)]
    fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
        if self.frames.len() == 1 && self.canvas.is_empty() {
            let mut tmp = vec![0u8; (self.width as usize) * (self.height as usize) * 4];
            blit_frame_into(
                &self.frames[0],
                &self.global_palette,
                self.width,
                self.height,
                &mut tmp,
            );
            let i = ((y * self.width + x) * 4) as usize;
            return tmp[i..i + 4].try_into().unwrap();
        }
        let i = ((y * self.width + x) * 4) as usize;
        self.canvas[i..i + 4].try_into().unwrap()
    }
}

impl Source for GifSource {
    fn kind(&self) -> Kind {
        Kind::Gif
    }

    fn shown(&mut self) {
        self.clock.restart();
        self.wall_origin = None;
        self.fps_gate.reset();
    }

    fn set_target(&mut self, width: u32, height: u32) {
        let size = compute_out_size((self.width, self.height), (width, height));
        if size != self.want_size {
            self.want_size = size;
            if size == (self.width, self.height) {
                self.scale_scratch.clear();
            }
            if self.sent.is_some() && size != self.last_size {
                self.sent = None;
            }
        }
    }

    fn poll(&mut self, now: Instant) -> Result<Option<Frame>, MediaError> {
        let pos = self.clock.position(now, Some(self.total));
        let wall = self.wall_elapsed(now);
        let target = self.frame_at(pos);
        // Always composite skipped delta frames onto the native canvas so disposal stays exact.
        self.show(target);
        let resized = self.last_size != self.want_size;
        let first_frame = self.generation == 0;
        if self.sent == Some(target) && !resized {
            if self.fps_gate.is_enabled() && self.fps_gate.next_due().is_none() {
                self.fps_gate.accept(wall);
            }
            return Ok(None);
        }
        if !resized && !first_frame {
            if !self.fps_gate.accept(wall) {
                return Ok(None);
            }
        } else if self.fps_gate.is_enabled() && self.fps_gate.next_due().is_none() {
            self.fps_gate.accept(wall);
        }
        self.sent = Some(target);
        let out_size = self.want_size;
        self.last_size = out_size;
        self.generation += 1;

        if self.frames.len() == 1 {
            let Some(cpu) = self.render_single_frame(out_size) else {
                return Ok(None);
            };
            return Ok(Some(Frame {
                generation: self.generation,
                data: FrameData::Cpu(cpu),
            }));
        }

        let (out_w, out_h) = out_size;
        let Some(out_len) = (out_w as usize)
            .checked_mul(out_h as usize)
            .and_then(|px| px.checked_mul(4))
        else {
            return Ok(None);
        };
        let native = (self.width, self.height);
        let Self {
            canvas,
            pool,
            scale_scratch,
            ..
        } = self;
        pool.retain(|b| b.len() == out_len);
        let pixels = if let Some(slot) = pool
            .iter_mut()
            .find(|b| Arc::strong_count(b) == 1 && Arc::weak_count(b) == 0)
        {
            if let Some(dst) = Arc::get_mut(slot) {
                if out_size == native {
                    dst.copy_from_slice(canvas);
                } else {
                    scale_bgra_into(canvas, native, out_size, scale_scratch, dst);
                }
            }
            Arc::clone(slot)
        } else {
            let buf: Arc<[u8]> = if out_size == native {
                canvas.as_slice().into()
            } else {
                let Some(mut b) = alloc_arc_zeroed(out_len) else {
                    return Ok(None);
                };
                if let Some(dst) = Arc::get_mut(&mut b) {
                    scale_bgra_into(canvas, native, out_size, scale_scratch, dst);
                }
                b
            };
            if pool.len() < 2 {
                pool.push(Arc::clone(&buf));
            }
            buf
        };
        Ok(Some(Frame {
            generation: self.generation,
            data: FrameData::Cpu(CpuFrame::from_bgra(out_w, out_h, pixels)),
        }))
    }

    fn next_frame_in(&mut self, now: Instant) -> Option<Duration> {
        let pos = self.clock.position(now, Some(self.total));
        let wall = self.wall_elapsed(now);
        let target = self.frame_at(pos);
        let resized = self.last_size != self.want_size;
        if resized || self.generation == 0 {
            return Some(Duration::ZERO);
        }
        if self.sent == Some(target)
            && self.fps_gate.is_enabled()
            && self.fps_gate.next_due().is_none()
        {
            self.fps_gate.accept(wall);
        }
        let gate_left = self
            .fps_gate
            .next_due()
            .map_or(Duration::ZERO, |due| due.saturating_sub(wall));
        if self.sent != Some(target) {
            return Some(gate_left);
        }
        let last = target + 1 == self.frames.len();
        if self.frames.len() < 2 || (last && !self.clock.looped()) {
            return None; // one picture, or played out
        }
        let end = self.ends[target];
        let left = end.saturating_sub(pos).div_f64(self.clock.speed());
        Some(left.max(gate_left).max(Duration::from_millis(1)))
    }

    fn idle(&mut self, _soft: bool) {
        self.pool.retain(|b| Arc::strong_count(b) > 1);
        self.scale_scratch.clear();
        if !self.has_backup {
            self.release_backup();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gif::{Encoder, Frame as GFrame, Repeat};

    /// 2x1 GIF: frame 0 paints the left pixel red (Keep), frame 1 paints the right one blue.
    fn write_gif(path: &Path, dispose0: DisposalMethod) {
        let palette = [255, 0, 0, 0, 0, 255, 0, 0, 0];
        let mut f = std::fs::File::create(path).unwrap();
        let mut enc = Encoder::new(&mut f, 2, 1, &palette).unwrap();
        enc.set_repeat(Repeat::Infinite).unwrap();

        let a = GFrame {
            width: 1,
            height: 1,
            delay: 10,
            dispose: dispose0,
            buffer: std::borrow::Cow::Borrowed(&[0]),
            ..GFrame::default()
        };
        enc.write_frame(&a).unwrap();

        let b = GFrame {
            left: 1,
            width: 1,
            height: 1,
            delay: 20,
            buffer: std::borrow::Cow::Borrowed(&[1]),
            ..GFrame::default()
        };
        enc.write_frame(&b).unwrap();
    }

    fn tmp(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("nsc-gif-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("t.gif")
    }

    #[test]
    fn a_canvas_too_large_to_hold_is_refused() {
        let p = tmp("huge");
        let mut bytes = b"GIF89a\xff\xff\xff\xff\x80\x00\x00".to_vec();
        bytes.extend_from_slice(&[0, 0, 0, 255, 255, 255]);
        bytes.extend_from_slice(&[0x2c, 0, 0, 0, 0, 1, 0, 1, 0, 0]);
        bytes.extend_from_slice(&[2, 2, 0x44, 0x01, 0]);
        bytes.push(0x3b);
        std::fs::write(&p, bytes).unwrap();
        let err = GifSource::open(&p, 1.0, true, 0).err().expect("refused");
        assert!(err.to_string().contains("too large"), "{err}");
        std::fs::remove_dir_all(p.parent().unwrap()).unwrap();
    }

    #[test]
    fn timeline_and_keep_disposal() {
        let p = tmp("keep");
        write_gif(&p, DisposalMethod::Keep);
        let mut g = GifSource::open(&p, 1.0, true, 0).unwrap();
        assert_eq!(g.total, Duration::from_millis(300));

        let t0 = Instant::now();
        assert!(g.poll(t0).unwrap().is_some());
        assert_eq!(g.pixel(0, 0), [0, 0, 255, 255]);

        assert!(
            g.poll(t0 + ms(50)).unwrap().is_none(),
            "same frame -> no upload"
        );
        assert!(g.poll(t0 + ms(150)).unwrap().is_some());
        assert_eq!(
            g.pixel(0, 0),
            [0, 0, 255, 255],
            "Keep leaves previous frame"
        );
        assert_eq!(g.pixel(1, 0), [255, 0, 0, 255]);

        g.poll(t0 + ms(310)).unwrap();
        assert_eq!(g.shown, Some(0));
        std::fs::remove_dir_all(p.parent().unwrap()).unwrap();
    }

    #[test]
    fn background_disposal_clears_rect() {
        let p = tmp("bg");
        write_gif(&p, DisposalMethod::Background);
        let mut g = GifSource::open(&p, 1.0, true, 0).unwrap();
        let t0 = Instant::now();
        g.poll(t0).unwrap();
        g.poll(t0 + ms(150)).unwrap();
        assert_eq!(
            g.pixel(0, 0),
            [0, 0, 0, 0],
            "Background disposal clears to transparent"
        );
        assert_eq!(g.pixel(1, 0), [255, 0, 0, 255]);
        std::fs::remove_dir_all(p.parent().unwrap()).unwrap();
    }

    #[test]
    fn pixels_no_frame_covered_are_transparent() {
        let p = tmp("uncovered");
        write_gif(&p, DisposalMethod::Keep);
        let mut g = GifSource::open(&p, 1.0, true, 0).unwrap();
        g.poll(Instant::now()).unwrap();
        assert_eq!(g.pixel(0, 0), [0, 0, 255, 255]);
        assert_eq!(g.pixel(1, 0), [0, 0, 0, 0], "not the background colour");
        std::fs::remove_dir_all(p.parent().unwrap()).unwrap();
    }

    #[test]
    fn a_transparent_key_named_as_background_stays_transparent() {
        let p = tmp("key");
        let mut bytes = b"GIF89a\x02\x00\x01\x00\x80\x00\x00".to_vec();
        bytes.extend_from_slice(&[255, 0, 255, 255, 0, 0]);
        bytes.extend_from_slice(&[0x21, 0xf9, 4, 0x01, 10, 0, 0, 0]);
        bytes.extend_from_slice(&[0x2c, 0, 0, 0, 0, 2, 0, 1, 0, 0]);
        bytes.extend_from_slice(&[2, 2, 0x44, 0x0a, 0]);
        bytes.push(0x3b);
        std::fs::write(&p, bytes).unwrap();
        let mut g = GifSource::open(&p, 1.0, true, 0).unwrap();
        g.poll(Instant::now()).unwrap();
        assert_eq!(g.pixel(0, 0), [0, 0, 0, 0], "the key colour is not painted");
        assert_eq!(g.pixel(1, 0), [0, 0, 255, 255]);
        std::fs::remove_dir_all(p.parent().unwrap()).unwrap();
    }

    #[test]
    fn shown_restarts_the_timeline() {
        let p = tmp("shown");
        write_gif(&p, DisposalMethod::Keep);
        let mut g = GifSource::open(&p, 1.0, false, 0).unwrap();
        let t0 = Instant::now();
        assert!(g.poll(t0).unwrap().is_some(), "loader pulls frame 0");
        g.shown();
        let t1 = t0 + ms(10_000);
        assert!(g.poll(t1).unwrap().is_none(), "still frame 0, nothing new");
        assert_eq!(g.shown, Some(0));
        assert!(g.poll(t1 + ms(150)).unwrap().is_some());
        assert_eq!(g.shown, Some(1));
        std::fs::remove_dir_all(p.parent().unwrap()).unwrap();
    }

    #[test]
    fn next_frame_in_follows_the_delays() {
        let p = tmp("next");
        write_gif(&p, DisposalMethod::Keep);
        let mut g = GifSource::open(&p, 2.0, true, 0).unwrap();
        let t0 = Instant::now();
        assert_eq!(
            g.next_frame_in(t0),
            Some(Duration::ZERO),
            "nothing shown yet"
        );
        g.poll(t0).unwrap();
        assert_eq!(g.next_frame_in(t0), Some(ms(50)));
        assert_eq!(g.next_frame_in(t0 + ms(30)), Some(ms(20)));
        assert_eq!(g.next_frame_in(t0 + ms(50)), Some(Duration::ZERO));
        g.poll(t0 + ms(50)).unwrap();
        assert_eq!(g.next_frame_in(t0 + ms(50)), Some(ms(100)));

        let mut g = GifSource::open(&p, 1.0, false, 0).unwrap();
        g.poll(t0).unwrap();
        assert_eq!(g.next_frame_in(t0 + ms(40)), Some(ms(60)));
        g.poll(t0 + ms(100)).unwrap();
        assert_eq!(g.next_frame_in(t0 + ms(100)), None);
        std::fs::remove_dir_all(p.parent().unwrap()).unwrap();
    }

    #[test]
    fn no_loop_stops_on_last_frame() {
        let p = tmp("noloop");
        write_gif(&p, DisposalMethod::Keep);
        let mut g = GifSource::open(&p, 1.0, false, 0).unwrap();
        let t0 = Instant::now();
        g.poll(t0).unwrap();
        g.poll(t0 + ms(10_000)).unwrap();
        assert_eq!(g.shown, Some(1));
        std::fs::remove_dir_all(p.parent().unwrap()).unwrap();
    }

    #[test]
    fn previous_disposal_releases_backup_when_unused_and_reuses_pool() {
        let p = tmp("prev-pool");
        write_gif(&p, DisposalMethod::Previous);
        let mut g = GifSource::open(&p, 1.0, true, 0).unwrap();
        let t0 = Instant::now();
        let f0 = g.poll(t0).unwrap().unwrap();
        assert!(
            !g.backup.is_empty(),
            "backup held while Previous frame is active"
        );
        let FrameData::Cpu(c0) = f0.data else {
            panic!("cpu frame");
        };
        let p0 = c0.pixels.as_ptr();
        let f1 = g.poll(t0 + ms(150)).unwrap().unwrap();
        assert_eq!(g.pixel(0, 0), [0, 0, 0, 0]);
        assert_eq!(g.pixel(1, 0), [255, 0, 0, 255]);
        assert!(
            g.backup.is_empty(),
            "backup must be released once Previous frame is disposed"
        );
        drop(c0);
        let f2 = g.poll(t0 + ms(310)).unwrap().unwrap();
        let FrameData::Cpu(c2) = f2.data else {
            panic!("cpu frame");
        };
        assert_eq!(c2.pixels.as_ptr(), p0);
        drop(f1);
        std::fs::remove_dir_all(p.parent().unwrap()).unwrap();
    }

    #[test]
    fn one_frame_gif_skips_canvas_allocation_and_scales_cleanly() {
        let p = tmp("single");
        let palette = [255, 0, 0, 0, 255, 0];
        let mut f = std::fs::File::create(&p).unwrap();
        let mut enc = Encoder::new(&mut f, 64, 48, &palette).unwrap();
        enc.write_frame(&GFrame {
            width: 64,
            height: 48,
            delay: 10,
            dispose: DisposalMethod::Keep,
            buffer: std::borrow::Cow::Owned(vec![0u8; 64 * 48]),
            ..GFrame::default()
        })
        .unwrap();
        drop(enc);

        let mut g = GifSource::open(&p, 1.0, true, 0).unwrap();
        assert!(g.canvas.is_empty(), "1-frame GIF must not allocate canvas");
        let t0 = Instant::now();
        let f0 = g.poll(t0).unwrap().expect("frame 0");
        assert_eq!(f0.data.size(), (64, 48));
        assert!(g.canvas.is_empty());
        assert!(g.poll(t0 + ms(50)).unwrap().is_none());

        // Downscaling a 1-frame GIF still leaves canvas empty.
        g.set_target(16, 12);
        let f1 = g.poll(t0 + ms(50)).unwrap().expect("scaled frame");
        assert_eq!(f1.data.size(), (16, 12));
        assert!(g.canvas.is_empty());
        let FrameData::Cpu(c1) = &f1.data else {
            panic!("cpu frame");
        };
        assert_eq!(&c1.pixels[..4], &[0, 0, 255, 255]);
        std::fs::remove_dir_all(p.parent().unwrap()).unwrap();
    }

    #[test]
    fn gif_bucketed_downscale_preserves_canvas_disposal() {
        let p = tmp("scaled");
        let palette = [255, 0, 0, 0, 0, 255];
        let mut f = std::fs::File::create(&p).unwrap();
        let mut enc = Encoder::new(&mut f, 384, 216, &palette).unwrap();
        enc.set_repeat(Repeat::Infinite).unwrap();
        enc.write_frame(&GFrame {
            width: 384,
            height: 216,
            delay: 50,
            dispose: DisposalMethod::Keep,
            buffer: std::borrow::Cow::Owned(vec![0u8; 384 * 216]),
            ..GFrame::default()
        })
        .unwrap();
        enc.write_frame(&GFrame {
            width: 384,
            height: 216,
            delay: 50,
            dispose: DisposalMethod::Keep,
            buffer: std::borrow::Cow::Owned(vec![1u8; 384 * 216]),
            ..GFrame::default()
        })
        .unwrap();
        drop(enc);

        let mut g = GifSource::open(&p, 1.0, true, 0).unwrap();
        let t0 = Instant::now();
        // 384x216 with target 250x140 -> 256x160 (independent 64x32 non-power-of-2 bucket!)
        g.set_target(250, 140);
        let f0 = g.poll(t0).unwrap().expect("bucketed downscaled frame");
        assert_eq!(f0.data.size(), (256, 160));
        let FrameData::Cpu(c0) = &f0.data else {
            panic!("cpu frame");
        };
        assert_eq!(&c0.pixels[..4], &[0, 0, 255, 255]);
        assert!(g.poll(t0 + ms(10)).unwrap().is_none());

        // Growing target back to native re-emits immediately from the intact native canvas.
        g.set_target(384, 216);
        assert_eq!(g.next_frame_in(t0 + ms(10)), Some(Duration::ZERO));
        let f1 = g.poll(t0 + ms(10)).unwrap().expect("resized frame");
        assert_eq!(f1.data.size(), (384, 216));
        assert!(g.pool.iter().all(|b| b.len() == 384 * 216 * 4));

        drop((f0, f1));
        std::fs::remove_dir_all(p.parent().unwrap()).unwrap();
    }

    #[test]
    fn too_many_tiny_frames_are_rejected() {
        let p = tmp("frame-bomb");
        // Craft a minimal GIF with MAX_FRAMES + 1 tiny 1x1 frames (zero-copy raw bytes).
        let mut bytes = b"GIF89a\x01\x00\x01\x00\x80\x00\x00".to_vec();
        bytes.extend_from_slice(&[255, 0, 0, 0, 0, 0]);
        let frame_chunk: &[u8] = &[
            0x2c, 0, 0, 0, 0, 1, 0, 1, 0, 0, // 1x1 image descriptor
            2, 2, 0x44, 0x01, 0, // LZW clear, 0, end
        ];
        bytes.reserve(frame_chunk.len() * (MAX_FRAMES + 1) + 1);
        for _ in 0..=MAX_FRAMES {
            bytes.extend_from_slice(frame_chunk);
        }
        bytes.push(0x3b);
        std::fs::write(&p, bytes).unwrap();
        let err = GifSource::open(&p, 1.0, true, 0).err().expect("refused");
        assert!(err.to_string().contains("too many frames"), "{err}");
        std::fs::remove_dir_all(p.parent().unwrap()).unwrap();
    }

    /// 6x2 50fps GIF (5 frames x 20ms) exercising delta rects and Keep/Previous disposal.
    fn write_fast_delta_gif(path: &Path) {
        // 0 = red, 1 = green, 2 = blue, 3 = white
        let palette = [255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255];
        let mut f = std::fs::File::create(path).unwrap();
        let mut enc = Encoder::new(&mut f, 6, 2, &palette).unwrap();
        enc.set_repeat(Repeat::Infinite).unwrap();

        // Frame 0 (0..20ms): red at (0,0) Keep
        enc.write_frame(&GFrame {
            left: 0,
            top: 0,
            width: 1,
            height: 1,
            delay: 2,
            dispose: DisposalMethod::Keep,
            buffer: std::borrow::Cow::Borrowed(&[0]),
            ..GFrame::default()
        })
        .unwrap();
        // Frame 1 (20..40ms): green at (1,0) Keep (skipped at 25fps, must stay on canvas!)
        enc.write_frame(&GFrame {
            left: 1,
            top: 0,
            width: 1,
            height: 1,
            delay: 2,
            dispose: DisposalMethod::Keep,
            buffer: std::borrow::Cow::Borrowed(&[1]),
            ..GFrame::default()
        })
        .unwrap();
        // Frame 2 (40..60ms): blue at (2,0) Keep (emitted at 40ms)
        enc.write_frame(&GFrame {
            left: 2,
            top: 0,
            width: 1,
            height: 1,
            delay: 2,
            dispose: DisposalMethod::Keep,
            buffer: std::borrow::Cow::Borrowed(&[2]),
            ..GFrame::default()
        })
        .unwrap();
        // Frame 3 (60..80ms): white at (3,0) Previous (skipped at 25fps, must revert before frame 4!)
        enc.write_frame(&GFrame {
            left: 3,
            top: 0,
            width: 1,
            height: 1,
            delay: 2,
            dispose: DisposalMethod::Previous,
            buffer: std::borrow::Cow::Borrowed(&[3]),
            ..GFrame::default()
        })
        .unwrap();
        // Frame 4 (80..100ms): blue at (4,0) Keep (emitted at 80ms; (3,0) must be transparent again)
        enc.write_frame(&GFrame {
            left: 4,
            top: 0,
            width: 1,
            height: 1,
            delay: 2,
            dispose: DisposalMethod::Keep,
            buffer: std::borrow::Cow::Borrowed(&[2]),
            ..GFrame::default()
        })
        .unwrap();
    }

    #[test]
    fn fps_cap_composites_skipped_deltas_and_clamps_next_frame_in() {
        let p = tmp("fps-delta");
        write_fast_delta_gif(&p);
        let mut g = GifSource::open(&p, 1.0, true, 25).unwrap();
        let t0 = Instant::now();

        let f0 = g.poll(t0).unwrap().expect("frame 0 emitted");
        assert_eq!(f0.generation, 1);
        assert_eq!(g.next_frame_in(t0), Some(ms(40)));

        // Frame 1 at 20ms is gated out (zero upload), yet its delta rect is composited onto canvas.
        assert!(g.poll(t0 + ms(20)).unwrap().is_none());
        assert_eq!(g.generation, 1);
        assert_eq!(g.pixel(0, 0), [0, 0, 255, 255]);
        assert_eq!(g.pixel(1, 0), [0, 255, 0, 255]);
        assert_eq!(g.next_frame_in(t0 + ms(20)), Some(ms(20)));

        // Frame 2 at 40ms passes the gate and carries both frame 0 and skipped frame 1's pixels.
        assert_eq!(g.next_frame_in(t0 + ms(40)), Some(Duration::ZERO));
        let f2 = g.poll(t0 + ms(40)).unwrap().expect("frame 2 emitted");
        assert_eq!(f2.generation, 2);
        let FrameData::Cpu(c2) = &f2.data else {
            panic!("cpu frame");
        };
        assert_eq!(&c2.pixels[0..4], &[0, 0, 255, 255]);
        assert_eq!(&c2.pixels[4..8], &[0, 255, 0, 255]);
        assert_eq!(&c2.pixels[8..12], &[255, 0, 0, 255]);

        // Frame 3 (Previous) at 60ms is skipped; Frame 4 at 80ms reverts Frame 3 cleanly.
        assert!(g.poll(t0 + ms(60)).unwrap().is_none());
        assert_eq!(g.pixel(3, 0), [255, 255, 255, 255]);
        let f4 = g.poll(t0 + ms(80)).unwrap().expect("frame 4 emitted");
        assert_eq!(f4.generation, 3);
        assert_eq!(g.pixel(3, 0), [0, 0, 0, 0], "Previous disposal reverted");
        assert_eq!(g.pixel(4, 0), [255, 0, 0, 255]);

        drop((f0, f2, f4));
        std::fs::remove_dir_all(p.parent().unwrap()).unwrap();
    }

    #[test]
    fn fps_cap_non_looping_emits_final_frame_and_resize_bypasses_gate() {
        let p = tmp("fps-noloop-resize");
        let palette = [255, 0, 0, 0, 0, 255];
        let mut f = std::fs::File::create(&p).unwrap();
        let mut enc = Encoder::new(&mut f, 384, 216, &palette).unwrap();
        enc.write_frame(&GFrame {
            width: 384,
            height: 216,
            delay: 2,
            dispose: DisposalMethod::Keep,
            buffer: std::borrow::Cow::Owned(vec![0u8; 384 * 216]),
            ..GFrame::default()
        })
        .unwrap();
        enc.write_frame(&GFrame {
            width: 384,
            height: 216,
            delay: 2,
            dispose: DisposalMethod::Keep,
            buffer: std::borrow::Cow::Owned(vec![1u8; 384 * 216]),
            ..GFrame::default()
        })
        .unwrap();
        drop(enc);

        let mut g = GifSource::open(&p, 1.0, false, 10).unwrap();
        let t0 = Instant::now();
        g.set_target(250, 140);
        let f0 = g.poll(t0).unwrap().expect("frame 0");
        assert_eq!(f0.data.size(), (256, 160));
        assert_eq!(g.next_frame_in(t0), Some(ms(100)));

        // At 20ms frame 1 is composited on canvas, gated out, and next_frame_in waits until 100ms.
        assert!(g.poll(t0 + ms(20)).unwrap().is_none());
        assert_eq!(g.next_frame_in(t0 + ms(20)), Some(ms(80)));

        // A resize mid-gap still emits immediately at the new target size.
        g.set_target(384, 216);
        assert_eq!(g.next_frame_in(t0 + ms(30)), Some(Duration::ZERO));
        let fr = g.poll(t0 + ms(30)).unwrap().expect("resized frame");
        assert_eq!(fr.data.size(), (384, 216));
        assert_eq!(g.next_frame_in(t0 + ms(30)), None, "final frame now sent");

        // Fresh non-looping instance without resize: final frame emits cleanly at the 100ms gate.
        let mut g2 = GifSource::open(&p, 1.0, false, 10).unwrap();
        assert!(g2.poll(t0).unwrap().is_some());
        assert!(g2.poll(t0 + ms(20)).unwrap().is_none());
        assert_eq!(g2.next_frame_in(t0 + ms(20)), Some(ms(80)));
        assert_eq!(g2.next_frame_in(t0 + ms(100)), Some(Duration::ZERO));
        assert!(g2.poll(t0 + ms(100)).unwrap().is_some());
        assert_eq!(g2.next_frame_in(t0 + ms(100)), None);

        drop((f0, fr));
        std::fs::remove_dir_all(p.parent().unwrap()).unwrap();
    }

    #[test]
    fn fps_cap_respects_playback_speed_and_shown_reset() {
        let p = tmp("fps-speed");
        write_fast_delta_gif(&p);
        // 50fps GIF at 2x speed = 10ms/frame wall time, capped to 25fps (40ms wall gap).
        let mut g = GifSource::open(&p, 2.0, true, 25).unwrap();
        let t0 = Instant::now();
        assert!(g.poll(t0).unwrap().is_some());
        assert_eq!(g.next_frame_in(t0), Some(ms(40)));
        // At 40ms wall -> 80ms clip time -> frame 4!
        assert!(g.poll(t0 + ms(40)).unwrap().is_some());
        assert_eq!(g.shown, Some(4));

        // After shown() restarts timeline, next_frame_in anchors fps_gate to 40ms cleanly.
        g.shown();
        let t1 = t0 + ms(500);
        assert_eq!(g.next_frame_in(t1), Some(Duration::ZERO));
        let f_re = g.poll(t1).unwrap().expect("frame 0 after shown");
        assert_eq!(g.shown, Some(0));
        assert_eq!(g.next_frame_in(t1), Some(ms(40)));

        // Loader frame-0 followed immediately by shown() (sent == Some(0)) also anchors gate.
        g.shown();
        let t2 = t1 + ms(500);
        assert_eq!(g.next_frame_in(t2), Some(ms(40)));
        assert!(g.poll(t2).unwrap().is_none());
        assert!(g.poll(t2 + ms(10)).unwrap().is_none());
        assert!(g.poll(t2 + ms(40)).unwrap().is_some());
        assert_eq!(g.shown, Some(4));
        drop(f_re);
        std::fs::remove_dir_all(p.parent().unwrap()).unwrap();
    }

    fn ms(v: u64) -> Duration {
        Duration::from_millis(v)
    }
}
