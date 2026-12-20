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
use std::time::Duration;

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
    fns: VulkanFns,
    handle: *mut c_void,
    conv: Converter,
    released: Released,
}

// The Vulkan decoder handle is owned and used exclusively on the video worker thread.
unsafe impl Send for VulkanDecoder {}

impl VulkanDecoder {
    /// Open a Vulkan Video decoder on `node`.
    /// `shared`: true when `node` belongs to the compositor's GPU (enables DMA-BUF / opaque-FD export).
    /// `nv12_mods`: DRM format modifiers the compositor's EGL supports for NV12 DMA-BUF import.
    /// `gl_uuids`: compositor OpenGL driver + device UUIDs for `GL_EXT_memory_object_fd` (`OPAQUE_FD`) interop.
    pub fn new(
        codec: &Codec,
        node: &Path,
        width: u32,
        height: u32,
        shared: bool,
        nv12_mods: &[u64],
        gl_uuids: Option<&crate::config::GlUuids>,
    ) -> PipeResult<Self> {
        let c =
            vulkan_codec(codec).ok_or_else(|| format!("Vulkan Video doesn't support {codec:?}"))?;
        let h = helper()?;
        let fns = h.vulkan()?;
        let node_c = CString::new(node.as_os_str().as_encoded_bytes())
            .map_err(|_| "render node path contains a NUL byte".to_string())?;
        let render_dev = std::fs::metadata(node).map(|m| m.rdev()).unwrap_or(0);
        let (mods_ptr, mods_len) = if nv12_mods.is_empty() {
            (std::ptr::null(), 0)
        } else {
            (nv12_mods.as_ptr(), nv12_mods.len())
        };
        let (gl_driver_ptr, gl_devices_ptr, gl_devices_len) = match gl_uuids {
            Some(u) if !u.devices.is_empty() => (
                u.driver.as_ptr(),
                u.devices.as_ptr().cast::<u8>(),
                u.devices.len(),
            ),
            _ => (std::ptr::null(), std::ptr::null(), 0),
        };
        let mut err = [0 as c_char; 512];
        // SAFETY: C string, modifiers/UUID slices, and error buffer outlive the call.
        let handle = unsafe {
            (fns.open)(
                render_dev,
                node_c.as_ptr(),
                c,
                width,
                height,
                u8::from(shared),
                mods_ptr,
                mods_len,
                gl_driver_ptr,
                gl_devices_ptr,
                gl_devices_len,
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
            fns,
            handle,
            conv: Converter::default(),
            released: Released::default(),
        })
    }

    /// Whether frames currently stay in video memory, and if not, why.
    #[allow(dead_code)]
    pub fn in_video_memory(&self) -> (bool, String) {
        let mut buf = [0 as c_char; 512];
        // SAFETY: handle is alive; `buf` is 512 bytes.
        let on = unsafe { (self.fns.note)(self.handle, buf.as_mut_ptr(), buf.len()) };
        let why = unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        (on, why)
    }

    fn give_back(&mut self) {
        let tokens = std::mem::take(&mut *self.released.lock().unwrap_or_else(|e| e.into_inner()));
        let release_fn = self.fns.release;
        for token in tokens {
            // SAFETY: handle is alive; called exclusively on the decoder thread.
            unsafe { release_fn(self.handle, token) };
        }
    }

    fn last_error(&self) -> String {
        let mut buf = [0 as c_char; 512];
        // SAFETY: handle is alive; `buf` is 512 bytes.
        unsafe { (self.fns.error)(self.handle, buf.as_mut_ptr(), buf.len()) };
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
        let decode_fn = self.fns.decode;
        let mut sink = Sink {
            frames: out,
            conv: &mut self.conv,
            released: &self.released,
            epoch: self.h.epoch(),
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

    fn peek_ready_pts(&self) -> Option<Duration> {
        let mut pts_us: i64 = 0;
        // SAFETY: handle is alive; `pts_us` is a valid writable `i64`.
        let r = unsafe { (self.fns.next_ready_pts)(self.handle, &raw mut pts_us) };
        if r == 1 {
            Some(Duration::from_micros(u64::try_from(pts_us).unwrap_or(0)))
        } else {
            None
        }
    }

    fn convert_ready(&mut self, out: &mut VecDeque<DecodedFrame>) -> PipeResult<bool> {
        self.give_back();
        let convert_fn = self.fns.convert_next;
        let mut sink = Sink {
            frames: out,
            conv: &mut self.conv,
            released: &self.released,
            epoch: self.h.epoch(),
        };
        // SAFETY: handle and sink outlive the synchronous callback call.
        let r = unsafe { convert_fn(self.handle, on_gpu_frame, (&raw mut sink).cast()) };
        if r < 0 {
            return Err(self.last_error());
        }
        Ok(r == 1)
    }

    fn drop_ready(&mut self) -> PipeResult<bool> {
        self.give_back();
        let Some(drop_fn) = self.fns.drop_ready else {
            let mut discarded = VecDeque::new();
            return self.convert_ready(&mut discarded);
        };
        // SAFETY: handle is alive; called exclusively on the decoder thread.
        let r = unsafe { drop_fn(self.handle) };
        if r < 0 {
            return Err(self.last_error());
        }
        Ok(r == 1)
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
        // SAFETY: handle is alive; called exclusively on the decoder thread.
        unsafe { (self.fns.idle)(self.handle) };
    }

    fn refuse_video_memory(&mut self) {
        // SAFETY: handle is alive. Already-held DMA-BUFs stay valid until released.
        unsafe { (self.fns.export)(self.handle, 0) };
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

impl Drop for VulkanDecoder {
    fn drop(&mut self) {
        self.give_back();
        // SAFETY: closed exactly once; helper unloads with the last Arc.
        unsafe { (self.fns.close)(self.handle) };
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
            &[],
            None,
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
            &[],
            None,
        )
        .err()
        .unwrap();
        assert!(!err.is_empty());
    }
}
