//! PNG and JPEG: decoded once and downscaled to the cover's display size so large
//! images don't keep full-resolution textures in compositor VRAM or system RAM.

use std::io::Read;
use std::path::Path;
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use super::video::yuv::{halve_bgra_n, halvings_for};
use super::{Kind, MediaError, Source};
use crate::frame::{CpuFrame, Frame, FrameData, premul};

/// Maximum encoded file size accepted for a still image (128 MiB).
const MAX_FILE_BYTES: u64 = 128 << 20;
/// Maximum decoded BGRA pixel buffer size (512 MiB, enough for 8K RGBA and then some).
const MAX_BYTES: u64 = 512 << 20;

pub struct StillSource {
    orig_size: (u32, u32),
    opaque: bool,
    served_n: Option<u32>,
    want_n: u32,
    generation: u64,
    /// Decoded full-res frame, consumed and dropped on the first `poll()`.
    pending: Option<CpuFrame>,
    /// Weak handle to the last emitted pixels (kept alive by `Cover.current`), allowing
    /// further downscaling in memory with zero extra RAM and zero disk I/O.
    last_pixels: Option<Weak<[u8]>>,
    last_size: (u32, u32),
}

impl StillSource {
    pub fn open(path: &Path) -> Result<Self, MediaError> {
        let bytes = read_capped(path).map_err(|e| open_err(path, e))?;
        let cpu = decode_bgra(&bytes).map_err(|e| open_err(path, e))?;
        drop(bytes);
        let orig_size = (cpu.width, cpu.height);
        let opaque = cpu.is_opaque();
        Ok(Self {
            orig_size,
            opaque,
            served_n: None,
            want_n: 0,
            generation: 0,
            pending: Some(cpu),
            last_pixels: None,
            last_size: (0, 0),
        })
    }

    fn emit(&mut self, cpu: CpuFrame, n: u32) -> Frame {
        self.served_n = Some(n);
        self.last_pixels = Some(Arc::downgrade(&cpu.pixels));
        self.last_size = (cpu.width, cpu.height);
        self.generation += 1;
        Frame {
            generation: self.generation,
            data: FrameData::Cpu(cpu),
        }
    }

    fn make_frame(&self, w: u32, h: u32, pixels: Arc<[u8]>) -> CpuFrame {
        if self.opaque {
            CpuFrame::from_bgra_opaque(w, h, pixels)
        } else {
            CpuFrame::from_bgra(w, h, pixels)
        }
    }
}

fn read_capped(path: &Path) -> Result<Vec<u8>, String> {
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // Never block in open(2) if a FIFO/named pipe sits at `path`.
        opts.custom_flags(libc::O_NONBLOCK);
    }
    let file = opts.open(path).map_err(|e| e.to_string())?;
    let meta = file.metadata().map_err(|e| e.to_string())?;
    if meta.is_dir() {
        return Err("path is a directory".into());
    }
    if !meta.is_file() {
        return Err("not a regular file".into());
    }
    if meta.len() > MAX_FILE_BYTES {
        return Err(format!(
            "image file too large (> {} MiB)",
            MAX_FILE_BYTES >> 20
        ));
    }
    let mut bytes = Vec::with_capacity((meta.len() as usize).min(4 << 20));
    let n = file
        .take(MAX_FILE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if (n as u64) > MAX_FILE_BYTES {
        return Err(format!(
            "image file too large (> {} MiB)",
            MAX_FILE_BYTES >> 20
        ));
    }
    Ok(bytes)
}

fn checked_rgba_len(w: u32, h: u32) -> Result<usize, String> {
    if w == 0 || h == 0 {
        return Err("empty image".into());
    }
    let bytes = u64::from(w)
        .checked_mul(u64::from(h))
        .and_then(|px| px.checked_mul(4))
        .ok_or("image too large")?;
    if bytes > MAX_BYTES {
        return Err("image too large".into());
    }
    usize::try_from(bytes).map_err(|_| "image too large".to_string())
}

/// Allocates a single uninitialized `Arc<[u8]>` buffer of `w * h * 4` bytes and fills every
/// pixel from `pixels`, avoiding both intermediate `Vec -> Arc` copies and redundant `memset(0)`.
fn build_bgra(
    w: u32,
    h: u32,
    opaque: bool,
    mut src: impl Iterator<Item = [u8; 4]>,
) -> Result<CpuFrame, String> {
    use std::mem::MaybeUninit;
    let len = checked_rgba_len(w, h)?;
    // SAFETY: `len == w * h * 4` is an exact multiple of 4, so `as_chunks_mut::<4>().0`
    // spans all `len` bytes and this loop unconditionally writes every byte.
    let pixels = unsafe {
        crate::frame::alloc_arc_filled(len, |dst| {
            for px in dst.as_chunks_mut::<4>().0 {
                let [b, g, r, a] = src.next().unwrap_or([0, 0, 0, 255]);
                *px = [
                    MaybeUninit::new(b),
                    MaybeUninit::new(g),
                    MaybeUninit::new(r),
                    MaybeUninit::new(a),
                ];
            }
        })
    };
    Ok(if opaque {
        CpuFrame::from_bgra_opaque(w, h, pixels)
    } else {
        CpuFrame::from_bgra(w, h, pixels)
    })
}

/// PNG or JPEG, told apart by the signature (not the extension) -> premultiplied BGRA.
fn decode_bgra(bytes: &[u8]) -> Result<CpuFrame, String> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        decode_png(bytes)
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        decode_jpeg(bytes)
    } else {
        Err("not a PNG or JPEG image".into())
    }
}

fn decode_png(bytes: &[u8]) -> Result<CpuFrame, String> {
    let (w, h, has_alpha, mut rgba) = crate::media::png_dec::decode_png(bytes, MAX_BYTES)?;
    let expected = checked_rgba_len(w, h)?;
    if rgba.len() != expected {
        return Err("PNG pixel buffer size mismatch".into());
    }
    if has_alpha {
        for px in rgba.as_chunks_mut::<4>().0 {
            let [r, g, b, a] = *px;
            *px = [premul(b, a), premul(g, a), premul(r, a), a];
        }
        Ok(CpuFrame::from_bgra(w, h, Arc::from(rgba)))
    } else {
        for px in rgba.as_chunks_mut::<4>().0 {
            let [r, g, b, _] = *px;
            *px = [b, g, r, 255];
        }
        Ok(CpuFrame::from_bgra_opaque(w, h, Arc::from(rgba)))
    }
}

fn decode_jpeg(bytes: &[u8]) -> Result<CpuFrame, String> {
    use zune_jpeg::zune_core::{
        bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions,
    };
    // RGB, not RGBA: zune-jpeg converts CMYK/YCCK to RGBA wrongly (to RGB it's fine, and
    // that is what the image crate asked it for)
    let options = DecoderOptions::default()
        .jpeg_set_out_colorspace(ColorSpace::RGB)
        .set_strict_mode(false);
    let mut dec = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(bytes), options);
    dec.decode_headers().map_err(|e| e.to_string())?;
    let (w, h) = dec.dimensions().ok_or("JPEG without dimensions")?;
    let dim = |v: usize| u32::try_from(v).map_err(|_| "JPEG too large".to_string());
    let (w, h) = (dim(w)?, dim(h)?);
    // Reject oversized dimensions before zune-jpeg allocates its RGB output buffer.
    checked_rgba_len(w, h)?;
    let rgb = dec.decode().map_err(|e| e.to_string())?;
    let need = (w as usize)
        .checked_mul(h as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or("JPEG too large")?;
    if rgb.len() < need {
        return Err("truncated JPEG output".into());
    }
    build_bgra(
        w,
        h,
        true,
        rgb[..need]
            .as_chunks::<3>()
            .0
            .iter()
            .map(|&[r, g, b]| [b, g, r, 255]),
    )
}

/// Writes RGBA8 pixels as an uncompressed PNG (test fixtures, frame dumps).
#[cfg(test)]
pub(crate) fn write_png(path: &Path, width: u32, height: u32, rgba: &[u8]) {
    let bytes = encode_test_png(width, height, 6, 8, rgba);
    std::fs::write(path, bytes).unwrap();
}

#[cfg(test)]
fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

#[cfg(test)]
fn push_png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(tag);
    out.extend_from_slice(payload);
    let crc = crc32_ieee(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

#[cfg(test)]
fn encode_test_png(width: u32, height: u32, color_type: u8, bit_depth: u8, data: &[u8]) -> Vec<u8> {
    let channels: usize = match color_type {
        0 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => panic!("unsupported test color_type {color_type}"),
    };
    let row_bytes = (width as usize) * channels * usize::from(bit_depth / 8);
    assert_eq!(data.len(), row_bytes * (height as usize));

    let mut raw = Vec::with_capacity((row_bytes + 1) * (height as usize));
    for row in data.chunks_exact(row_bytes) {
        raw.push(0); // filter: None
        raw.extend_from_slice(row);
    }

    let mut zlib = Vec::with_capacity(raw.len() + 32);
    zlib.extend_from_slice(&[0x78, 0x01]);
    let mut pos = 0;
    loop {
        let rem = raw.len() - pos;
        let take = rem.min(65535);
        let last = pos + take == raw.len();
        zlib.push(u8::from(last));
        let len16 = take as u16;
        zlib.extend_from_slice(&len16.to_le_bytes());
        zlib.extend_from_slice(&(!len16).to_le_bytes());
        zlib.extend_from_slice(&raw[pos..pos + take]);
        pos += take;
        if last {
            break;
        }
    }
    let (mut s1, mut s2) = (1u32, 0u32);
    for &b in &raw {
        s1 = (s1 + u32::from(b)) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    zlib.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = bit_depth;
    ihdr[9] = color_type;

    let mut out = Vec::with_capacity(zlib.len() + 64);
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    push_png_chunk(&mut out, b"IHDR", &ihdr);
    push_png_chunk(&mut out, b"IDAT", &zlib);
    push_png_chunk(&mut out, b"IEND", &[]);
    out
}

impl Source for StillSource {
    fn kind(&self) -> Kind {
        Kind::Still
    }

    fn set_target(&mut self, width: u32, height: u32) {
        self.want_n = halvings_for(
            self.orig_size.0 as usize,
            self.orig_size.1 as usize,
            (width, height),
        );
    }

    fn needs_reopen(&self) -> bool {
        self.served_n.is_some_and(|served| self.want_n < served)
    }

    fn poll(&mut self, _now: Instant) -> Result<Option<Frame>, MediaError> {
        if let Some(cpu) = self.pending.take() {
            let n = self.want_n;
            let out = if n == 0 {
                cpu
            } else {
                let (w, h, pixels) = halve_bgra_n(&cpu.pixels, cpu.width, cpu.height, n);
                self.make_frame(w, h, pixels)
            };
            return Ok(Some(self.emit(out, n)));
        }
        if let Some(served) = self.served_n
            && self.want_n > served
            && let Some(prev) = self.last_pixels.as_ref().and_then(Weak::upgrade)
        {
            let steps = self.want_n - served;
            let (w, h, pixels) = halve_bgra_n(&prev, self.last_size.0, self.last_size.1, steps);
            drop(prev);
            let frame = self.make_frame(w, h, pixels);
            return Ok(Some(self.emit(frame, self.want_n)));
        }
        Ok(None)
    }

    fn next_frame_in(&mut self, _now: Instant) -> Option<Duration> {
        let ready = self.pending.is_some()
            || self.served_n.is_some_and(|served| {
                self.want_n > served
                    && self
                        .last_pixels
                        .as_ref()
                        .is_some_and(|w| w.strong_count() > 0)
            });
        ready.then_some(Duration::ZERO)
    }
}

fn open_err(path: &Path, e: impl std::fmt::Display) -> MediaError {
    MediaError::Open {
        path: path.display().to_string(),
        reason: e.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_roundtrip_once() {
        let dir = std::env::temp_dir().join(format!("nsc-still-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.png");
        write_png(&p, 3, 2, &[255, 0, 0, 255].repeat(6));

        let mut s = StillSource::open(&p).unwrap();
        let f = s
            .poll(Instant::now())
            .unwrap()
            .expect("first poll gives frame");
        assert_eq!(f.data.size(), (3, 2));
        assert!(
            s.poll(Instant::now()).unwrap().is_none(),
            "still image is sent once"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn png_color_types_become_bgra() {
        struct Case<'a> {
            color: u8,
            depth: u8,
            pixel: &'a [u8],
            want: [u8; 4],
            opaque: bool,
        }
        let cases = [
            Case {
                color: 2,
                depth: 8,
                pixel: &[10, 20, 30],
                want: [30, 20, 10, 255],
                opaque: true,
            },
            Case {
                color: 0,
                depth: 8,
                pixel: &[77],
                want: [77, 77, 77, 255],
                opaque: true,
            },
            Case {
                color: 4,
                depth: 8,
                pixel: &[77, 128],
                want: [premul(77, 128), premul(77, 128), premul(77, 128), 128],
                opaque: false,
            },
            // 16-bit samples keep their high byte; all-0xFF alpha is detected as opaque
            Case {
                color: 6,
                depth: 16,
                pixel: &[0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xff, 0xff],
                want: [0x9a, 0x56, 0x12, 0xff],
                opaque: true,
            },
        ];
        for c in cases {
            let f = decode_bgra(&encode_test_png(1, 1, c.color, c.depth, c.pixel)).unwrap();
            assert_eq!(
                (f.width, f.height, &*f.pixels, f.is_opaque()),
                (1, 1, c.want.as_slice(), c.opaque),
                "color={} depth={}",
                c.color,
                c.depth
            );
        }
    }

    #[test]
    fn jpeg_decodes_to_bgra() {
        // 16x16 #ff8000, YCbCr 4:2:0
        let f = decode_bgra(include_bytes!("../../tests/data/orange.jpg")).unwrap();
        assert_eq!((f.width, f.height, f.pixels.len()), (16, 16, 16 * 16 * 4));
        assert!(f.is_opaque());
        let [b, g, r, a] = f.pixels[..4] else {
            unreachable!()
        };
        assert!(
            r > 240 && (110..150).contains(&g) && b < 15 && a == 255,
            "{:?}",
            &f.pixels[..4]
        );
    }

    #[test]
    fn cmyk_jpeg_matches_rgb() {
        // the same magenta-to-cyan gradient saved as RGB and as CMYK
        let rgb = decode_bgra(include_bytes!("../../tests/data/gradient.jpg")).unwrap();
        let cmyk = decode_bgra(include_bytes!("../../tests/data/gradient-cmyk.jpg")).unwrap();
        assert_eq!(
            (cmyk.width, cmyk.height, cmyk.pixels.len()),
            (16, 64, rgb.pixels.len())
        );
        for c in 0..4 {
            let mean = |px: &[u8]| {
                px.iter()
                    .skip(c)
                    .step_by(4)
                    .map(|&v| f64::from(v))
                    .sum::<f64>()
                    / f64::from(cmyk.width * cmyk.height)
            };
            let (a, b) = (mean(&rgb.pixels), mean(&cmyk.pixels));
            assert!((a - b).abs() < 8.0, "channel {c}: RGB {a:.0}, CMYK {b:.0}");
        }
    }

    #[test]
    fn oversized_png_header_and_build_bgra_are_rejected_without_oom() {
        // Valid-CRC 22000x22000 8-bit grayscale PNG header (~1.93 GiB RGBA > 512 MiB cap).
        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&22_000u32.to_be_bytes());
        ihdr[4..8].copy_from_slice(&22_000u32.to_be_bytes());
        ihdr[8] = 8;
        ihdr[9] = 0;
        let mut bad = Vec::new();
        bad.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        push_png_chunk(&mut bad, b"IHDR", &ihdr);
        push_png_chunk(
            &mut bad,
            b"IDAT",
            &[
                0x78, 0x01, 0x01, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x01,
            ],
        );
        push_png_chunk(&mut bad, b"IEND", &[]);
        assert!(decode_bgra(&bad).is_err());

        // Direct build_bgra cap check (16384x16384 * 4 = 1 GiB > 512 MiB).
        assert!(build_bgra(16_384, 16_384, true, std::iter::empty()).is_err());
    }

    #[test]
    fn directory_and_fifo_are_rejected_without_blocking() {
        let dir = std::env::temp_dir().join(format!("nsc-still-special-{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).unwrap();

        assert!(matches!(
            StillSource::open(&dir),
            Err(MediaError::Open { .. })
        ));
        let play = crate::config::PlayParams {
            path: dir.clone(),
            speed: 1.0,
            looped: true,
            max_fps: 0,
        };
        assert!(matches!(
            crate::media::open(&play, &crate::config::Settings::default()),
            Err(MediaError::Open { .. })
        ));

        #[cfg(unix)]
        {
            use std::ffi::CString;
            let fifo = dir.join("hang.png");
            let cpath = CString::new(fifo.to_str().unwrap()).unwrap();
            assert_eq!(unsafe { libc::mkfifo(cpath.as_ptr(), 0o600) }, 0);
            assert!(matches!(
                StillSource::open(&fifo),
                Err(MediaError::Open { .. })
            ));
            let play_fifo = crate::config::PlayParams {
                path: fifo,
                speed: 1.0,
                looped: true,
                max_fps: 0,
            };
            assert!(matches!(
                crate::media::open(&play_fifo, &crate::config::Settings::default()),
                Err(MediaError::Open { .. })
            ));
        }

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn garbage_is_an_error_not_a_panic() {
        let dir = std::env::temp_dir().join(format!("nsc-still-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("bad.png");
        // not an image at all, and a right signature with a broken body
        for bytes in [
            &b"not a png"[..],
            b"\x89PNG\r\n\x1a\nbroken",
            b"\xff\xd8\xff\xe0broken",
        ] {
            std::fs::write(&p, bytes).unwrap();
            assert!(matches!(
                StillSource::open(&p),
                Err(MediaError::Open { .. })
            ));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn still_downscales_on_target_shrinks_in_memory_and_requests_reopen_on_grow() {
        let dir = std::env::temp_dir().join(format!("nsc-still-scale-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("big.png");
        // 64x48 solid red RGBA (premul BGRA [0, 0, 255, 255])
        write_png(&p, 64, 48, &[255, 0, 0, 255].repeat(64 * 48));

        // Initial target before first poll halves off-thread before handing out frame 1
        let mut s = StillSource::open(&p).unwrap();
        s.set_target(30, 20);
        let f1 = s
            .poll(Instant::now())
            .unwrap()
            .expect("initial halved frame");
        assert_eq!(f1.generation, 1);
        assert_eq!(f1.data.size(), (32, 24));
        assert!(!s.needs_reopen());
        assert!(s.poll(Instant::now()).unwrap().is_none());

        // Shrink: halves in memory via Weak handle to f1 (zero disk I/O)
        s.set_target(10, 10);
        assert!(!s.needs_reopen());
        assert_eq!(s.next_frame_in(Instant::now()), Some(Duration::ZERO));
        let f2 = s.poll(Instant::now()).unwrap().expect("shrunk in memory");
        assert_eq!(f2.generation, 2);
        assert_eq!(f2.data.size(), (16, 12));
        let FrameData::Cpu(c2) = &f2.data else {
            panic!("cpu frame");
        };
        assert_eq!(&c2.pixels[..4], &[0, 0, 255, 255]);
        drop(f1);

        // Grow beyond served resolution: requests async reopen from disk
        s.set_target(64, 48);
        assert!(s.needs_reopen());
        assert!(s.poll(Instant::now()).unwrap().is_none());

        // Dropping target back down cancels the reopen request
        s.set_target(10, 10);
        assert!(!s.needs_reopen());

        // Target (0, 0) means native resolution -> needs reopen
        s.set_target(0, 0);
        assert!(s.needs_reopen());

        drop(f2);
        std::fs::remove_dir_all(&dir).ok();
    }
}
