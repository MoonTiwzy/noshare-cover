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

use super::video::yuv::{halve_bgra_into, halvings_for};
use super::{Kind, MediaError, Source};
use crate::clock::PlaybackClock;
use crate::frame::{CpuFrame, Frame, FrameData};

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
    canvas: Vec<u8>,
    /// Reused across `DisposalMethod::Previous` frames; allocated lazily if used.
    backup: Vec<u8>,
    has_backup: bool,
    /// Two-slot output buffer pool: avoids allocating a new `Arc<[u8]>` on every frame.
    pool: Vec<Arc<[u8]>>,
    /// Requested halvings for display-sized output (`canvas` always stays native for disposal).
    want_n: u32,
    /// Halvings of the last emitted frame.
    last_n: u32,
    /// Reused scratch for multi-step (`want_n >= 2`) BGRA halving.
    half_scratch: [Vec<u8>; 2],
    /// Index of the last composited frame; `None` means a clean canvas.
    shown: Option<usize>,
    clock: PlaybackClock,
    generation: u64,
    sent: Option<usize>,
}

/// The most a canvas may take (as for a PNG); indexed frames (1 Bpp) cap at half that
/// (same total pixel budget as before, at 4x lower RAM).
const MAX_BYTES: u64 = 512 << 20;
const MAX_INDEXED_BYTES: u64 = MAX_BYTES / 2;

impl GifSource {
    pub fn open(path: &Path, speed: f64, looped: bool) -> Result<Self, MediaError> {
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
        if u64::from(width) * u64::from(height) * 4 > MAX_BYTES {
            return Err(err(&format_args!("{width}x{height} is too large")));
        }
        let global_palette = dec
            .global_palette()
            .map(palette_to_bgra)
            .unwrap_or([[0; 4]; 256]);

        let mut frames = Vec::new();
        let mut ends = Vec::new();
        let mut total = Duration::ZERO;
        let mut held = 0u64;
        while let Some(f) = dec.read_next_frame().map_err(|e| err(&e))? {
            held += f.buffer.len() as u64;
            if held > MAX_INDEXED_BYTES {
                return Err(err(&"too many large frames"));
            }
            // Delay is in centiseconds; browsers and the original plugin treat 0 and 1 as 10.
            let cs = if f.delay <= 1 { 10 } else { u64::from(f.delay) };
            let delay = super::ms(cs * 10);
            total += delay;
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

        let px = width as usize * height as usize;
        Ok(Self {
            width,
            height,
            global_palette,
            frames,
            ends,
            total,
            canvas: vec![0; px * 4],
            backup: Vec::new(),
            has_backup: false,
            pool: Vec::with_capacity(2),
            want_n: 0,
            last_n: 0,
            half_scratch: Default::default(),
            shown: None,
            clock: PlaybackClock::new(speed, looped),
            generation: 0,
            sent: None,
        })
    }

    fn clear_canvas(&mut self) {
        self.canvas.fill(0);
        self.shown = None;
        self.has_backup = false;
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
        let x1 = (left + w).min(self.width) as usize * 4;
        let y1 = (top + h).min(self.height);
        for y in top.min(self.height)..y1 {
            let row = (y * self.width) as usize * 4;
            self.canvas[row + x0..row + x1].fill(0);
        }
    }

    fn blit(&mut self, index: usize) {
        let f = &self.frames[index];
        let pal = f.palette.as_deref().unwrap_or(&self.global_palette);
        let (left, top, fw) = (f.left, f.top, f.width);
        let trans = f.transparent;
        let max_y = f.height.min(self.height.saturating_sub(top));
        let max_x = fw.min(self.width.saturating_sub(left));
        if max_x == 0 || max_y == 0 {
            return;
        }
        for y in 0..max_y {
            let s_row = (y * fw) as usize;
            let d_row = ((top + y) * self.width + left) as usize * 4;
            let Some(src) = f.indices.get(s_row..s_row + max_x as usize) else {
                break;
            };
            let dst = &mut self.canvas[d_row..d_row + max_x as usize * 4];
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
        }
        self.blit(next);
        self.shown = Some(next);
    }

    fn show(&mut self, target: usize) {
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

    #[cfg(test)]
    fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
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
    }

    fn set_target(&mut self, width: u32, height: u32) {
        let n = halvings_for(self.width as usize, self.height as usize, (width, height));
        if n != self.want_n {
            self.want_n = n;
            if n < 2 {
                self.half_scratch = Default::default();
            }
            if self.sent.is_some() && n != self.last_n {
                self.sent = None;
            }
        }
    }

    fn poll(&mut self, now: Instant) -> Result<Option<Frame>, MediaError> {
        let pos = self.clock.position(now, Some(self.total));
        let target = self.frame_at(pos);
        self.show(target);
        if self.sent == Some(target) && self.last_n == self.want_n {
            return Ok(None);
        }
        self.sent = Some(target);
        let n = self.want_n;
        self.last_n = n;
        self.generation += 1;
        let (out_w, out_h) = (self.width >> n, self.height >> n);
        let out_len = out_w as usize * out_h as usize * 4;
        let Self {
            canvas,
            width,
            height,
            pool,
            half_scratch,
            ..
        } = self;
        pool.retain(|b| b.len() == out_len);
        let pixels = if let Some(slot) = pool.iter_mut().find(|b| Arc::strong_count(b) == 1) {
            if let Some(dst) = Arc::get_mut(slot) {
                if n == 0 {
                    dst.copy_from_slice(canvas);
                } else {
                    halve_bgra_into(canvas, *width, *height, n, half_scratch, dst);
                }
            }
            Arc::clone(slot)
        } else {
            let buf: Arc<[u8]> = if n == 0 {
                canvas.as_slice().into()
            } else {
                let mut b: Arc<[u8]> = std::iter::repeat_n(0u8, out_len).collect();
                if let Some(dst) = Arc::get_mut(&mut b) {
                    halve_bgra_into(canvas, *width, *height, n, half_scratch, dst);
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
        let target = self.frame_at(pos);
        if self.sent != Some(target) || self.last_n != self.want_n {
            return Some(Duration::ZERO);
        }
        let last = target + 1 == self.frames.len();
        if self.frames.len() < 2 || (last && !self.clock.looped()) {
            return None; // one picture, or played out
        }
        // where this frame ends on the clip's timeline
        let end = self.ends[target];
        let left = end.saturating_sub(pos).div_f64(self.clock.speed());
        Some(left.max(Duration::from_millis(1)))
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
        // 65535 x 65535 on paper (17 GB as a canvas), one 1x1 frame in the file
        let mut bytes = b"GIF89a\xff\xff\xff\xff\x80\x00\x00".to_vec();
        bytes.extend_from_slice(&[0, 0, 0, 255, 255, 255]); // global palette, 2 colours
        bytes.extend_from_slice(&[0x2c, 0, 0, 0, 0, 1, 0, 1, 0, 0]); // image 1x1
        bytes.extend_from_slice(&[2, 2, 0x44, 0x01, 0]); // LZW: clear, 0, end
        bytes.push(0x3b);
        std::fs::write(&p, bytes).unwrap();
        let err = GifSource::open(&p, 1.0, true).err().expect("refused");
        assert!(err.to_string().contains("too large"), "{err}");
        std::fs::remove_dir_all(p.parent().unwrap()).unwrap();
    }

    #[test]
    fn timeline_and_keep_disposal() {
        let p = tmp("keep");
        write_gif(&p, DisposalMethod::Keep);
        let mut g = GifSource::open(&p, 1.0, true).unwrap();
        assert_eq!(g.total, Duration::from_millis(300));

        let t0 = Instant::now();
        assert!(g.poll(t0).unwrap().is_some());
        assert_eq!(g.pixel(0, 0), [0, 0, 255, 255]); // red in BGRA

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
        assert_eq!(g.pixel(1, 0), [255, 0, 0, 255]); // blue

        // loop: back to frame 0, the canvas is rebuilt from scratch
        g.poll(t0 + ms(310)).unwrap();
        assert_eq!(g.shown, Some(0));
        std::fs::remove_dir_all(p.parent().unwrap()).unwrap();
    }

    #[test]
    fn background_disposal_clears_rect() {
        let p = tmp("bg");
        write_gif(&p, DisposalMethod::Background); // background index 0: red in the palette
        let mut g = GifSource::open(&p, 1.0, true).unwrap();
        let t0 = Instant::now();
        g.poll(t0).unwrap();
        g.poll(t0 + ms(150)).unwrap();
        assert_eq!(
            g.pixel(0, 0),
            [0, 0, 0, 0],
            "Background disposal clears to transparent"
        );
        assert_eq!(g.pixel(1, 0), [255, 0, 0, 255]); // blue
        std::fs::remove_dir_all(p.parent().unwrap()).unwrap();
    }

    #[test]
    fn pixels_no_frame_covered_are_transparent() {
        let p = tmp("uncovered");
        write_gif(&p, DisposalMethod::Keep); // background index 0: red in the palette
        let mut g = GifSource::open(&p, 1.0, true).unwrap();
        g.poll(Instant::now()).unwrap();
        assert_eq!(g.pixel(0, 0), [0, 0, 255, 255]); // frame 0: red
        assert_eq!(g.pixel(1, 0), [0, 0, 0, 0], "not the background colour");
        std::fs::remove_dir_all(p.parent().unwrap()).unwrap();
    }

    #[test]
    fn a_transparent_key_named_as_background_stays_transparent() {
        let p = tmp("key");
        // 2x1, palette [magenta, red], background index 0, and index 0 is also the frame's
        // transparent colour: the left pixel is see-through, the right one red.
        let mut bytes = b"GIF89a\x02\x00\x01\x00\x80\x00\x00".to_vec();
        bytes.extend_from_slice(&[255, 0, 255, 255, 0, 0]); // global palette
        bytes.extend_from_slice(&[0x21, 0xf9, 4, 0x01, 10, 0, 0, 0]); // GCE: transparent 0
        bytes.extend_from_slice(&[0x2c, 0, 0, 0, 0, 2, 0, 1, 0, 0]); // image 2x1
        bytes.extend_from_slice(&[2, 2, 0x44, 0x0a, 0]); // LZW: clear, 0, 1, end
        bytes.push(0x3b);
        std::fs::write(&p, bytes).unwrap();
        let mut g = GifSource::open(&p, 1.0, true).unwrap();
        g.poll(Instant::now()).unwrap();
        assert_eq!(g.pixel(0, 0), [0, 0, 0, 0], "the key colour is not painted");
        assert_eq!(g.pixel(1, 0), [0, 0, 255, 255]); // red in BGRA
        std::fs::remove_dir_all(p.parent().unwrap()).unwrap();
    }

    #[test]
    fn shown_restarts_the_timeline() {
        let p = tmp("shown");
        write_gif(&p, DisposalMethod::Keep);
        let mut g = GifSource::open(&p, 1.0, false).unwrap();
        let t0 = Instant::now();
        assert!(g.poll(t0).unwrap().is_some(), "loader pulls frame 0");
        // shown for the first time long after the loader was done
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
        write_gif(&p, DisposalMethod::Keep); // 100 ms, then 200 ms
        let mut g = GifSource::open(&p, 2.0, true).unwrap();
        let t0 = Instant::now();
        assert_eq!(
            g.next_frame_in(t0),
            Some(Duration::ZERO),
            "nothing shown yet"
        );
        g.poll(t0).unwrap();
        // at double speed the first frame lasts 50 ms
        assert_eq!(g.next_frame_in(t0), Some(ms(50)));
        assert_eq!(g.next_frame_in(t0 + ms(30)), Some(ms(20)));
        assert_eq!(g.next_frame_in(t0 + ms(50)), Some(Duration::ZERO));
        g.poll(t0 + ms(50)).unwrap();
        assert_eq!(g.next_frame_in(t0 + ms(50)), Some(ms(100)));

        // without a loop the last frame stays
        let mut g = GifSource::open(&p, 1.0, false).unwrap();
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
        let mut g = GifSource::open(&p, 1.0, false).unwrap();
        let t0 = Instant::now();
        g.poll(t0).unwrap();
        g.poll(t0 + ms(10_000)).unwrap();
        assert_eq!(g.shown, Some(1));
        std::fs::remove_dir_all(p.parent().unwrap()).unwrap();
    }

    #[test]
    fn previous_disposal_and_output_buffer_reuse() {
        let p = tmp("prev-pool");
        write_gif(&p, DisposalMethod::Previous);
        let mut g = GifSource::open(&p, 1.0, true).unwrap();
        let t0 = Instant::now();
        let f0 = g.poll(t0).unwrap().unwrap();
        let FrameData::Cpu(c0) = f0.data else {
            panic!("cpu frame");
        };
        let p0 = c0.pixels.as_ptr();
        let f1 = g.poll(t0 + ms(150)).unwrap().unwrap();
        // frame 0 disposed with Previous -> restored blank canvas before frame 1
        assert_eq!(g.pixel(0, 0), [0, 0, 0, 0]);
        assert_eq!(g.pixel(1, 0), [255, 0, 0, 255]);
        drop(c0);
        // looping back to frame 0 reuses c0's Arc buffer from the 2-slot pool
        let f2 = g.poll(t0 + ms(310)).unwrap().unwrap();
        let FrameData::Cpu(c2) = f2.data else {
            panic!("cpu frame");
        };
        assert_eq!(c2.pixels.as_ptr(), p0);
        drop(f1);
        std::fs::remove_dir_all(p.parent().unwrap()).unwrap();
    }

    #[test]
    fn gif_halves_output_to_target_without_breaking_canvas_disposal() {
        let p = tmp("scaled");
        let palette = [255, 0, 0, 0, 0, 255];
        let mut f = std::fs::File::create(&p).unwrap();
        let mut enc = Encoder::new(&mut f, 64, 48, &palette).unwrap();
        enc.set_repeat(Repeat::Infinite).unwrap();
        enc.write_frame(&GFrame {
            width: 64,
            height: 48,
            delay: 50,
            dispose: DisposalMethod::Keep,
            buffer: std::borrow::Cow::Owned(vec![0u8; 64 * 48]),
            ..GFrame::default()
        })
        .unwrap();
        enc.write_frame(&GFrame {
            width: 64,
            height: 48,
            delay: 50,
            dispose: DisposalMethod::Keep,
            buffer: std::borrow::Cow::Owned(vec![1u8; 64 * 48]),
            ..GFrame::default()
        })
        .unwrap();
        drop(enc);

        let mut g = GifSource::open(&p, 1.0, true).unwrap();
        let t0 = Instant::now();
        g.set_target(10, 10);
        let f0 = g.poll(t0).unwrap().expect("initial halved frame");
        assert_eq!(f0.data.size(), (16, 12));
        let FrameData::Cpu(c0) = &f0.data else {
            panic!("cpu frame");
        };
        assert_eq!(&c0.pixels[..4], &[0, 0, 255, 255]); // red in BGRA
        assert!(g.poll(t0 + ms(10)).unwrap().is_none());

        // Growing target back to native re-emits immediately from the intact native canvas
        g.set_target(64, 48);
        assert_eq!(g.next_frame_in(t0 + ms(10)), Some(Duration::ZERO));
        let f1 = g.poll(t0 + ms(10)).unwrap().expect("resized frame");
        assert_eq!(f1.data.size(), (64, 48));
        assert!(g.half_scratch.iter().all(Vec::is_empty));
        assert!(g.pool.iter().all(|b| b.len() == 64 * 48 * 4));

        drop((f0, f1));
        std::fs::remove_dir_all(p.parent().unwrap()).unwrap();
    }

    fn ms(v: u64) -> Duration {
        Duration::from_millis(v)
    }
}
