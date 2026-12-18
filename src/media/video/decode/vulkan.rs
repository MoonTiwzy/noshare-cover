//! Vulkan Video (NVIDIA, AMD, Intel): zero-CUDA hardware decoding via `gpu-helper.so`.
//!
//! Decoding, YUV->BGRA compute conversion (8-bit NV12 and 10-bit P010, BT.601/709/2020),
//! downscaling to cover target size, and tiled DMA-BUF export live inside the embedded
//! `gpu-helper.so` (loaded once from a memfd and shared with VA-API).
//!
//! When the compositor draws on the same GPU (`shared = true`), frames stay in video
//! memory as exported DMA-BUFs (`NSC_KIND_DMABUF`). On cross-GPU setups or after
//! `refuse_video_memory()`, the helper switches to `HOST_VISIBLE` linear BGRA8 readback
//! (`NSC_KIND_BGRA`, zero CPU YUV conversion).

use std::collections::VecDeque;
use std::ffi::{CStr, CString, c_char, c_void};
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::sync::Arc;

use crate::media::video::decode::gpu_helper::{
    GpuHelper, Released, Sink, VulkanFns, helper, on_gpu_frame,
};
use crate::media::video::pipeline::{Codec, DecodedFrame, Decoder, Packet, PipeResult};
use crate::media::video::yuv::Converter;

fn vulkan_codec(codec: &Codec) -> Option<u32> {
    Some(match codec {
        Codec::H264 => 1,
        Codec::Hevc => 2,
        Codec::Vp9 => 3,
        Codec::Av1 => 4,
        Codec::Vp8 | Codec::Other(_) => return None,
    })
}

pub struct VulkanDecoder {
    h: Arc<GpuHelper>,
    handle: *mut c_void,
    conv: Converter,
    released: Released,
}

// The Vulkan decoder handle is owned and used exclusively on the video worker thread.
unsafe impl Send for VulkanDecoder {}

impl VulkanDecoder {
    /// Open a Vulkan Video decoder on `node`.
    /// `shared`: true when `node` belongs to the compositor's GPU (enables DMA-BUF export).
    pub fn new(
        codec: &Codec,
        node: &Path,
        width: u32,
        height: u32,
        shared: bool,
    ) -> PipeResult<Self> {
        let c =
            vulkan_codec(codec).ok_or_else(|| format!("Vulkan Video doesn't support {codec:?}"))?;
        let h = helper()?;
        let fns = h.vulkan()?;
        let node_c = CString::new(node.as_os_str().as_encoded_bytes())
            .map_err(|_| "render node path contains a NUL byte".to_string())?;
        let render_dev = std::fs::metadata(node).map(|m| m.rdev()).unwrap_or(0);
        let mut err = [0 as c_char; 512];
        // SAFETY: C string and error buffer outlive the call.
        let handle = unsafe {
            (fns.open)(
                render_dev,
                node_c.as_ptr(),
                c,
                width,
                height,
                u8::from(shared),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if handle.is_null() {
            // SAFETY: helper writes a NUL-terminated UTF-8 message into `err`.
            let msg = unsafe { CStr::from_ptr(err.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            return Err(if msg.is_empty() {
                "Vulkan Video: failed to open".into()
            } else {
                msg
            });
        }
        Ok(Self {
            h,
            handle,
            conv: Converter::default(),
            released: Released::default(),
        })
    }

    fn fns(&self) -> &VulkanFns {
        self.h
            .vulkan()
            .expect("VulkanDecoder opened with VulkanFns present")
    }

    /// Whether frames currently stay in video memory, and if not, why.
    #[allow(dead_code)]
    pub fn in_video_memory(&self) -> (bool, String) {
        let mut buf = [0 as c_char; 512];
        // SAFETY: handle is alive; `buf` is 512 bytes.
        let on = unsafe { (self.fns().note)(self.handle, buf.as_mut_ptr(), buf.len()) };
        let why = unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        (on, why)
    }

    fn give_back(&mut self) {
        let tokens = std::mem::take(&mut *self.released.lock().unwrap_or_else(|e| e.into_inner()));
        let release_fn = self.fns().release;
        for token in tokens {
            // SAFETY: handle is alive; called exclusively on the decoder thread.
            unsafe { release_fn(self.handle, token) };
        }
    }

    fn last_error(&self) -> String {
        let mut buf = [0 as c_char; 512];
        // SAFETY: handle is alive; `buf` is 512 bytes.
        unsafe { (self.fns().error)(self.handle, buf.as_mut_ptr(), buf.len()) };
        let msg = unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        if msg.is_empty() {
            "Vulkan Video: decode failed".into()
        } else {
            msg
        }
    }
}

impl Decoder for VulkanDecoder {
    fn name(&self) -> &'static str {
        "Vulkan Video (GPU)"
    }

    fn decode(&mut self, packet: &Packet) -> PipeResult<Vec<DecodedFrame>> {
        let mut out = VecDeque::new();
        self.decode_into(packet, &mut out)?;
        Ok(out.into())
    }

    fn decode_into(&mut self, packet: &Packet, out: &mut VecDeque<DecodedFrame>) -> PipeResult<()> {
        self.give_back();
        let decode_fn = self.fns().decode;
        let mut sink = Sink {
            frames: out,
            conv: &mut self.conv,
            released: &self.released,
        };
        let pts_us = i64::try_from(packet.pts.as_micros()).unwrap_or(i64::MAX);
        // SAFETY: packet data and sink outlive the synchronous callback call.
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
        let flush_fn = self.fns().flush;
        let mut sink = Sink {
            frames: out,
            conv: &mut self.conv,
            released: &self.released,
        };
        // SAFETY: handle and sink outlive the synchronous callback call.
        let r = unsafe { flush_fn(self.handle, on_gpu_frame, (&raw mut sink).cast()) };
        if r != 0 {
            return Err(self.last_error());
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.give_back();
        // SAFETY: handle is alive.
        unsafe { (self.fns().reset)(self.handle) };
    }

    fn set_target(&mut self, width: u32, height: u32) {
        self.conv.set_target(width, height);
        // SAFETY: handle is alive.
        unsafe { (self.fns().set_target)(self.handle, width, height) };
    }

    fn idle(&mut self) {
        self.conv.idle();
        self.give_back();
        // SAFETY: handle is alive; called exclusively on the decoder thread.
        unsafe { (self.fns().idle)(self.handle) };
    }

    fn refuse_video_memory(&mut self) {
        // SAFETY: handle is alive. Already-held DMA-BUFs stay valid until released.
        unsafe { (self.fns().export)(self.handle, 0) };
    }
}

impl Drop for VulkanDecoder {
    fn drop(&mut self) {
        self.give_back();
        // SAFETY: closed exactly once; helper unloads with the last Arc.
        unsafe { (self.fns().close)(self.handle) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vulkan_codec_ids_match_helper() {
        assert_eq!(vulkan_codec(&Codec::H264), Some(1));
        assert_eq!(vulkan_codec(&Codec::Hevc), Some(2));
        assert_eq!(vulkan_codec(&Codec::Vp9), Some(3));
        assert_eq!(vulkan_codec(&Codec::Av1), Some(4));
        assert_eq!(vulkan_codec(&Codec::Vp8), None);
        assert_eq!(vulkan_codec(&Codec::Other("x".into())), None);
    }

    #[test]
    fn vp8_is_rejected_without_loading_helper() {
        let err = VulkanDecoder::new(
            &Codec::Vp8,
            Path::new("/nonexistent/renderD999"),
            640,
            360,
            false,
        )
        .err()
        .unwrap();
        assert!(err.contains("Vp8"), "{err}");
    }

    #[test]
    fn missing_helper_or_device_is_an_error() {
        let err = VulkanDecoder::new(
            &Codec::H264,
            Path::new("/nonexistent/renderD999"),
            640,
            360,
            false,
        )
        .err()
        .unwrap();
        assert!(!err.is_empty());
    }
}
