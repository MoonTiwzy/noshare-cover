//! VA-API (Intel, AMD; NVIDIA via nvidia-vaapi-driver).
//!
//! Decoding lives in the unified `gpu-helper.so` (cros-codecs on top of lazily dlopen'd
//! libva), embedded in the plugin as bytes and loaded once from a memfd alongside Vulkan
//! Video. Without libva, VA-API is unavailable, while the plugin still loads and keeps
//! working on Vulkan Video or CPU.

use std::collections::VecDeque;
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::Path;
use std::sync::Arc;

use crate::media::video::decode::gpu_helper::{
    GpuHelper, Released, Sink, VaapiFns, helper, on_gpu_frame,
};
use crate::media::video::pipeline::{Codec, DecodedFrame, Decoder, Packet, PipeResult};
use crate::media::video::yuv::Converter;

fn helper_codec(codec: &Codec) -> Option<u32> {
    Some(match codec {
        Codec::H264 => 1,
        Codec::Hevc => 2,
        Codec::Vp8 => 3,
        Codec::Vp9 => 4,
        Codec::Av1 => 5,
        Codec::Other(_) => return None,
    })
}

pub struct VaapiDecoder {
    h: Arc<GpuHelper>,
    fns: VaapiFns,
    handle: *mut c_void,
    conv: Converter,
    released: Released,
}

// The VA context is used only from the decoder thread: opened, used and closed
// by a single owner; the pointer never escapes.
unsafe impl Send for VaapiDecoder {}

impl VaapiDecoder {
    /// `shared`: the compositor draws with this GPU. Frames are then handed out in video
    /// memory, if the GPU has a video processor for it; if not, as everywhere else.
    pub fn new(codec: &Codec, node: &Path, shared: bool) -> PipeResult<Self> {
        let c = helper_codec(codec).ok_or_else(|| format!("VA-API doesn't support {codec:?}"))?;
        let h = helper()?;
        let fns = h.vaapi()?;
        let node_c = CString::new(node.as_os_str().as_encoded_bytes())
            .map_err(|_| "render node path contains a NUL byte".to_string())?;
        let mut err = [0 as c_char; 512];
        // SAFETY: the C string and error buffer outlive the call.
        let handle = unsafe { (fns.open)(node_c.as_ptr(), c, err.as_mut_ptr(), err.len()) };
        if handle.is_null() {
            // SAFETY: the helper writes a C string into err.
            let msg = unsafe { CStr::from_ptr(err.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            return Err(if msg.is_empty() {
                "VA-API: failed to open".into()
            } else {
                msg
            });
        }
        // SAFETY: handle is alive. A refusal only means frames come the other way.
        if shared {
            unsafe { (fns.export)(handle, true) };
        }
        Ok(Self {
            h,
            fns,
            handle,
            conv: Converter::default(),
            released: Released::default(),
        })
    }

    /// Whether frames stay in video memory, and if not, the helper's reason.
    #[allow(dead_code)]
    pub fn in_video_memory(&self) -> (bool, String) {
        let mut buf = [0 as c_char; 512];
        // SAFETY: handle is alive; the buffer is 512 bytes.
        let on = unsafe { (self.fns.note)(self.handle, buf.as_mut_ptr(), buf.len()) };
        let why = unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        (on, why)
    }

    /// Hand the pictures nobody shows any more back to the helper.
    fn give_back(&mut self) {
        let tokens = std::mem::take(&mut *self.released.lock().unwrap_or_else(|e| e.into_inner()));
        let release_fn = self.fns.release;
        for token in tokens {
            // SAFETY: handle is alive; we are on the decoder thread.
            unsafe { release_fn(self.handle, token) };
        }
    }

    fn last_error(&self) -> String {
        let mut buf = [0 as c_char; 512];
        // SAFETY: handle is alive; the buffer is 512 bytes.
        unsafe { (self.fns.error)(self.handle, buf.as_mut_ptr(), buf.len()) };
        let msg = unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        if msg.is_empty() {
            "VA-API: decode failed".into()
        } else {
            msg
        }
    }
}

impl Decoder for VaapiDecoder {
    fn name(&self) -> &'static str {
        "VA-API (GPU)"
    }

    fn decode(&mut self, packet: &Packet) -> PipeResult<Vec<DecodedFrame>> {
        let mut out = VecDeque::new();
        self.decode_into(packet, &mut out)?;
        Ok(out.into())
    }

    fn decode_into(&mut self, packet: &Packet, out: &mut VecDeque<DecodedFrame>) -> PipeResult<()> {
        self.give_back();
        let decode_fn = self.fns.decode;
        let mut sink = Sink {
            frames: out,
            conv: &mut self.conv,
            released: &self.released,
            epoch: self.h.epoch(),
        };
        let pts_us = i64::try_from(packet.pts.as_micros()).unwrap_or(i64::MAX);
        // SAFETY: the packet and sink outlive the call; the callback is synchronous.
        let r = unsafe {
            decode_fn(
                self.handle,
                packet.data.as_ptr(),
                packet.data.len(),
                pts_us,
                on_gpu_frame,
                (&raw mut sink).cast(),
            )
        };
        if r != 0 {
            return Err(self.last_error());
        }
        Ok(())
    }

    fn flush(&mut self) -> PipeResult<Vec<DecodedFrame>> {
        let mut out = VecDeque::new();
        self.flush_into(&mut out)?;
        Ok(out.into())
    }

    fn flush_into(&mut self, out: &mut VecDeque<DecodedFrame>) -> PipeResult<()> {
        self.give_back();
        let flush_fn = self.fns.flush;
        let mut sink = Sink {
            frames: out,
            conv: &mut self.conv,
            released: &self.released,
            epoch: self.h.epoch(),
        };
        // SAFETY: same as in decode.
        let r = unsafe { flush_fn(self.handle, on_gpu_frame, (&raw mut sink).cast()) };
        if r != 0 {
            return Err(self.last_error());
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.give_back();
        // SAFETY: handle is alive.
        unsafe { (self.fns.reset)(self.handle) };
    }

    fn set_target(&mut self, width: u32, height: u32) {
        self.conv.set_target(width, height);
        // SAFETY: handle is alive.
        unsafe { (self.fns.set_target)(self.handle, width, height) };
    }

    fn set_output_nv12(&mut self, enable: bool) {
        self.conv.set_output_nv12(enable);
    }

    fn idle(&mut self) {
        self.conv.idle();
        self.give_back();
        // SAFETY: handle is alive; we are on the decoder thread.
        unsafe { (self.fns.idle)(self.handle) };
    }

    fn refuse_video_memory(&mut self) {
        // SAFETY: handle is alive. The pictures still out stay valid until dropped.
        unsafe { (self.fns.export)(self.handle, false) };
    }

    fn take_evicted_buffers(&mut self) -> Vec<u64> {
        let mut out = Vec::new();
        let mut buf = [0u64; 32];
        loop {
            // SAFETY: handle is alive; `buf` has capacity 32.
            let n = unsafe { (self.fns.take_evicted)(self.handle, buf.as_mut_ptr(), buf.len()) };
            let count = n.min(buf.len());
            for &raw_id in &buf[..count] {
                let id = self.h.remap_buffer_id(raw_id);
                if id != 0 {
                    out.push(id);
                }
            }
            if n < buf.len() {
                break;
            }
        }
        out
    }
}

impl Drop for VaapiDecoder {
    fn drop(&mut self) {
        self.give_back();
        // SAFETY: closed exactly once; the helper is unloaded with the last Arc.
        unsafe { (self.fns.close)(self.handle) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::FrameData;
    use crate::media::video::decode::gpu_helper::{
        NSC_KIND_NV12, NSC_MATRIX_BT601, NSC_MATRIX_BT709, NSC_MATRIX_BT2020, NscGpuFrame,
    };
    use crate::media::video::yuv::{Chroma, ChromaPlanes, Matrix, Plane, YuvImage};

    #[test]
    fn codes_match_helper() {
        assert_eq!(helper_codec(&Codec::H264), Some(1));
        assert_eq!(helper_codec(&Codec::Av1), Some(5));
        assert_eq!(helper_codec(&Codec::Other("x".into())), None);
    }

    /// The pixels of a frame in video memory, as BGRA.
    #[cfg(all(any(nsc_gpu_incbin, nsc_gpu_embedded), feature = "cpu-ffmpeg"))]
    fn read_back(dec: &VaapiDecoder, d: &crate::frame::DmaBufFrame) -> Vec<u8> {
        let mut px = vec![0u8; (d.width * d.height * 4) as usize];
        // SAFETY: handle is alive; the buffer is as large as said. Strip the
        // reload-epoch upper bits added by gpu_helper::remap_buffer_id.
        let raw_id = d.buffer & 0xFFFF_FFFF;
        let r = unsafe { (dec.fns.read)(dec.handle, raw_id, px.as_mut_ptr(), px.len()) };
        assert_eq!(r, 0, "{}", dec.last_error());
        if &d.fourcc.to_le_bytes() == b"XB24" {
            for p in px.as_chunks_mut::<4>().0 {
                p.swap(0, 2);
            }
        }
        px
    }

    /// Mean absolute difference of the colour channels of two BGRA pictures.
    #[cfg(all(any(nsc_gpu_incbin, nsc_gpu_embedded), feature = "cpu-ffmpeg"))]
    fn mean_diff(a: &[u8], b: &[u8]) -> f64 {
        let sum: u64 = a
            .as_chunks::<4>()
            .0
            .iter()
            .zip(b.as_chunks::<4>().0)
            .map(|(p, q)| (0..3).map(|i| u64::from(p[i].abs_diff(q[i]))).sum::<u64>())
            .sum();
        sum as f64 / (a.len() / 4 * 3) as f64
    }

    /// A frame converted by the GPU's video processor is the picture the CPU path makes
    /// of it: same matrix, same range, no other colour mapping. On the render node in
    /// NSC_TEST_GPU with the clips in NSC_TEST_MEDIA; skipped without them.
    #[cfg(all(any(nsc_gpu_incbin, nsc_gpu_embedded), feature = "cpu-ffmpeg"))]
    #[test]
    fn a_frame_in_video_memory_looks_like_the_cpu_one() {
        use crate::media::video::decode::ffmpeg::FfmpegDecoder;
        use crate::media::video::demux;
        use std::time::Duration;
        let (Some(node), Some(dir)) = (
            std::env::var_os("NSC_TEST_GPU").map(std::path::PathBuf::from),
            std::env::var_os("NSC_TEST_MEDIA").map(std::path::PathBuf::from),
        ) else {
            return;
        };
        let path = dir.join("h264.mp4");
        if !path.exists() {
            return;
        }
        let mut gpu = VaapiDecoder::new(&Codec::H264, &node, true).unwrap();
        let (on, why) = gpu.in_video_memory();
        assert!(on, "no video processor on {}: {why}", node.display());
        let Ok(mut cpu) = FfmpegDecoder::with_threads(&Codec::H264, 1) else {
            eprintln!("no libavcodec - skipping");
            return;
        };

        let mut d = demux::open(&path).unwrap();
        let mut same_moment = |gpu: &mut VaapiDecoder, cpu: &mut FfmpegDecoder, nth: usize| {
            let (mut seen, mut from_cpu) = (0, Vec::new());
            let mut kept: Option<DecodedFrame> = None;
            loop {
                if let Some(g) = &kept
                    && let Some(c) = from_cpu.iter().position(|c: &DecodedFrame| {
                        c.pts.abs_diff(g.pts) < Duration::from_millis(1)
                    })
                {
                    return (kept.take().unwrap(), from_cpu.swap_remove(c));
                }
                let p = d.next_packet().unwrap().expect("the clip is long enough");
                from_cpu.extend(cpu.decode(&p).unwrap());
                for f in gpu.decode(&p).unwrap() {
                    if seen == nth {
                        kept = Some(f);
                    }
                    seen += 1;
                }
            }
        };
        let pictures = |gpu: &VaapiDecoder, g: &DecodedFrame, c: &DecodedFrame| {
            let (FrameData::DmaBuf(g), FrameData::Cpu(c)) = (&g.data, &c.data) else {
                panic!("the frame left video memory: {}", gpu.in_video_memory().1)
            };
            assert_eq!((g.width, g.height), (c.width, c.height));
            (
                (g.width, g.height),
                mean_diff(&read_back(gpu, g), &c.pixels),
            )
        };

        let (g, c) = same_moment(&mut gpu, &mut cpu, 30);
        let (size, diff) = pictures(&gpu, &g, &c);
        assert_eq!(size, (640, 360));
        eprintln!("GPU vs CPU picture: {diff:.2} levels apart on average");
        assert!(
            diff < 2.5,
            "the GPU's picture is off by {diff:.2} levels on average"
        );
        drop((g, c));

        gpu.set_target(320, 180);
        cpu.set_target(320, 180);
        let (g, c) = same_moment(&mut gpu, &mut cpu, 30);
        let (size, diff) = pictures(&gpu, &g, &c);
        assert_eq!(size, (320, 180));
        eprintln!("at half the size: {diff:.2} levels apart on average");
        assert!(diff < 4.0, "the scaled picture is off by {diff:.2} levels");
    }

    fn nv12_frame(
        (w, h): (usize, usize),
        strides: (usize, usize),
        (y, u, v): (u8, u8, u8),
        (matrix, full_range): (u8, bool),
    ) -> (NscGpuFrame, Vec<u8>, Vec<u8>) {
        let ys = vec![y; strides.0 * (h - 1) + w];
        let uv_len = strides.1 * (h.div_ceil(2) - 1) + w.div_ceil(2) * 2;
        let uvs: Vec<u8> = [u, v].into_iter().cycle().take(uv_len).collect();
        let f = NscGpuFrame {
            pts_us: 0,
            modifier: 0,
            token: 0,
            buffer_id: 0,
            plane0: ys.as_ptr(),
            plane1: uvs.as_ptr(),
            width: w as u32,
            height: h as u32,
            kind: NSC_KIND_NV12,
            fourcc: 0,
            num_planes: 0,
            fds: [-1; 4],
            offsets: [0; 4],
            strides: [strides.0 as u32, strides.1 as u32, 0, 0],
            color_matrix: matrix,
            color_range: u8::from(full_range),
            _pad: [0; 2],
        };
        (f, ys, uvs)
    }

    fn through_on_frame(f: &NscGpuFrame) -> crate::frame::CpuFrame {
        let (mut conv, released) = (Converter::default(), Released::default());
        let mut frames = VecDeque::new();
        let mut sink = Sink {
            frames: &mut frames,
            conv: &mut conv,
            released: &released,
            epoch: 1,
        };
        // SAFETY: the sink and the frame (with its planes) outlive the call.
        unsafe { on_gpu_frame((&raw mut sink).cast(), f) };
        assert_eq!(frames.len(), 1, "on_gpu_frame made no frame");
        let FrameData::Cpu(cpu) = frames.pop_front().unwrap().data else {
            panic!("a frame in memory came out in video memory");
        };
        cpu
    }

    /// A frame that comes through memory is converted with the matrix and range the
    /// helper read from the stream, not with a guess from its height.
    #[test]
    fn a_frame_in_memory_has_the_streams_colours() {
        let (size, strides, yuv) = ((4, 4), (4, 4), (60, 90, 200));
        let convert = |matrix: Matrix, full_range: bool| {
            let (f, ys, uvs) = nv12_frame(size, strides, yuv, (NSC_MATRIX_BT709, false));
            let img = YuvImage {
                width: f.width,
                height: f.height,
                bit_depth: 8,
                chroma: Chroma::Sub420,
                matrix,
                full_range,
                y: Plane {
                    data: &ys,
                    stride: f.strides[0] as usize,
                },
                uv: ChromaPlanes::Interleaved(Plane {
                    data: &uvs,
                    stride: f.strides[1] as usize,
                }),
            };
            Converter::default().convert(&img).unwrap().pixels.to_vec()
        };
        let mut seen = Vec::new();
        for (code, matrix, full_range) in [
            (NSC_MATRIX_BT709, Matrix::Bt709, false),
            (NSC_MATRIX_BT601, Matrix::Bt601, false),
            (NSC_MATRIX_BT2020, Matrix::Bt2020, false),
            (NSC_MATRIX_BT709, Matrix::Bt709, true),
            (NSC_MATRIX_BT2020, Matrix::Bt2020, true),
        ] {
            let (f, _ys, _uvs) = nv12_frame(size, strides, yuv, (code, full_range));
            let got = through_on_frame(&f).pixels.to_vec();
            assert_eq!(
                got,
                convert(matrix, full_range),
                "{matrix:?}, full {full_range}"
            );
            assert!(
                !seen.contains(&got),
                "{matrix:?}, full {full_range}: same as another"
            );
            seen.push(got);
        }
        // full range black stays a dark grey, the way it was coded
        let (f, _ys, _uvs) = nv12_frame(size, strides, (16, 128, 128), (NSC_MATRIX_BT709, true));
        assert_eq!(through_on_frame(&f).pixels[..3], [16, 16, 16]);
    }

    #[test]
    fn a_frame_in_memory_with_an_odd_width() {
        let (f, _ys, _uvs) = nv12_frame((5, 3), (5, 6), (120, 128, 128), (NSC_MATRIX_BT601, false));
        let cpu = through_on_frame(&f);
        assert_eq!((cpu.width, cpu.height), (5, 3));
    }

    #[test]
    fn missing_helper_or_device_is_an_error() {
        let e = VaapiDecoder::new(&Codec::H264, Path::new("/nonexistent/renderD999"), false)
            .err()
            .unwrap();
        eprintln!("VA-API without a device: {e}");
        assert!(!e.is_empty());
        #[cfg(any(nsc_gpu_incbin, nsc_gpu_embedded))]
        assert!(
            e.contains("VA-API on") || e.contains("libva") || e.contains("libgbm"),
            "{e}"
        );
    }
}
