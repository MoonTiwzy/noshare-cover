//! Vulkan Video (`VK_KHR_video_decode_queue`) stateless hardware video decoder
//! with compute YCbCr -> RGB conversion and zero-copy DMA-BUF export.

pub mod compute;
pub mod device;
pub mod output;
pub mod session;
pub mod shader;
pub mod vp9_parser;

mod av1;
mod h264;
mod h265;
mod vp9;

use std::ptr::null;
use std::sync::Arc;

use compute::{ComputePipeline, ConvertRequest};
use device::VkContext;
use output::{OutputHandle, OutputRing};
use session::{DisplayTarget, VideoSession};
use shader::{ChromaSiting, ColorMatrix};

/// Minimum downscaled output dimension when shrinking toward `target` (matches `vaapi.rs`).
pub const MIN_OUT_DIM: u32 = 16;
/// Width bucket granularity in pixels for compute downscaling (absorbs small window resizes
/// without DMA-BUF ring reallocations while capping 4K streams on 1440p/1080p targets cleanly).
pub const OUT_BUCKET: u32 = 128;

/// Supported Vulkan Video decode codecs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VkCodec {
    H264,
    H265,
    Vp9,
    Av1,
}

impl VkCodec {
    /// Convert ABI v5 `VK_CODEC_*` constant to [`VkCodec`].
    pub const fn from_abi_id(id: u32) -> Option<Self> {
        match id {
            crate::VK_CODEC_H264 => Some(Self::H264),
            crate::VK_CODEC_HEVC => Some(Self::H265),
            crate::VK_CODEC_VP9 => Some(Self::Vp9),
            crate::VK_CODEC_AV1 => Some(Self::Av1),
            _ => None,
        }
    }

    /// Corresponding `VK_VIDEO_CODEC_OPERATION_DECODE_*_BIT_KHR`.
    #[inline]
    pub const fn codec_op(self) -> crate::vk_sys::VkFlags {
        match self {
            Self::H264 => crate::vk_sys::VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR,
            Self::H265 => crate::vk_sys::VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR,
            Self::Vp9 => crate::vk_sys::VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR,
            Self::Av1 => crate::vk_sys::VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR,
        }
    }

    /// Short lowercase codec label for diagnostics.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::H264 => "h264",
            Self::H265 => "h265",
            Self::Vp9 => "vp9",
            Self::Av1 => "av1",
        }
    }
}

/// Outcome of feeding one encoded packet to a [`CodecPipeline`] or [`VkDecoder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeStatus {
    /// Packet decoded cleanly (zero or more display-ready frames emitted).
    Ok,
    /// Codec needs more packets before producing a frame (parameter sets or reorder delay).
    NeedMoreData,
    /// Stream profile, bit depth, or resolution is unsupported by Vulkan Video; caller
    /// should fall back cleanly to VA-API or CPU decode.
    Unsupported,
}

/// A decoded picture inside the codec's active [`VideoSession`] ready for compute
/// color conversion, cropping, scaling, and output.
#[derive(Clone, Copy, Debug)]
pub struct ReadyPicture {
    /// Decoded YCbCr surface location (`DpbSlot` in COINCIDE or `AuxDst` in DISTINCT / film grain).
    pub target: DisplayTarget,
    /// Presentation timestamp in microseconds.
    pub pts_us: i64,
    /// Display crop rectangle inside the decoded luma plane `(x, y, w, h)` in pixels.
    pub crop_x: u32,
    pub crop_y: u32,
    pub crop_w: u32,
    pub crop_h: u32,
    /// Chroma subsampling divisors `(2, 2)` 4:2:0, `(2, 1)` 4:2:2, `(1, 1)` 4:4:4/Mono.
    pub sub_x: u32,
    pub sub_y: u32,
    /// Sample bit depth (`8`, `10`, or `12`).
    pub bit_depth: u8,
    /// `false` = limited/TV range, `true` = full/PC range.
    pub full_range: bool,
    /// YCbCr -> RGB color matrix.
    pub matrix: ColorMatrix,
    /// Chroma sample siting relative to luma pixels.
    pub siting: ChromaSiting,
}

/// Per-codec stateless Vulkan Video decoder implemented by `h264`, `h265`, `av1`, and `vp9`.
pub trait CodecPipeline: Send {
    /// Parse and decode one encoded access unit / packet, pushing display-ready pictures
    /// in presentation order into `out`.
    fn decode_packet(
        &mut self,
        data: &[u8],
        pts_us: i64,
        out: &mut Vec<ReadyPicture>,
    ) -> Result<DecodeStatus, String>;

    /// Drain all buffered reorder pictures in presentation order into `out` (EOS).
    fn flush(&mut self, out: &mut Vec<ReadyPicture>) -> Result<(), String>;

    /// Reset DPB and reorder queues for a seek / discontinuity while keeping the
    /// `VkVideoSessionKHR` alive (issues `RESET_BIT` when a session exists).
    fn reset(&mut self) -> Result<(), String>;

    /// Borrow the active [`VideoSession`] once created from stream headers.
    fn session_mut(&mut self) -> Option<&mut VideoSession>;

    /// Called immediately after `ComputePipeline` finishes reading `target` (compute fence
    /// already waited), so the codec can recycle `AuxDst` or unreferenced DPB slots.
    fn finish_display(&mut self, target: DisplayTarget);

    /// Release transient scratch memory during soft idle (`idle(false)`), keeping the
    /// `VkVideoSessionKHR` and active DPB state intact for mid-GOP resume.
    fn trim_idle(&mut self) {
        if let Some(sess) = self.session_mut() {
            sess.trim_idle();
        }
    }
}

/// Compute aspect-preserving output dimensions covering `target`, rounded up to
/// [`OUT_BUCKET`]px width buckets so small window resizes avoid DMA-BUF ring churn
/// while 4K sources downscale cleanly to 1440p/1080p/window sizes without ever upscaling.
pub fn compute_out_size(src: (u32, u32), target: (u32, u32)) -> (u32, u32) {
    let (sw, sh) = (src.0.max(1), src.1.max(1));
    let (tw, th) = target;
    if tw == 0 || th == 0 {
        return (sw, sh);
    }
    let min_w = tw.max(MIN_OUT_DIM);
    let min_h = th.max(MIN_OUT_DIM);
    if sw <= min_w || sh <= min_h {
        return (sw, sh);
    }

    let req_w_for_h = (u64::from(sw) * u64::from(min_h)).div_ceil(u64::from(sh));
    let needed_w = u64::from(min_w).max(req_w_for_h);
    let bucket_w = needed_w
        .div_ceil(u64::from(OUT_BUCKET))
        .saturating_mul(u64::from(OUT_BUCKET));
    if bucket_w >= u64::from(sw) {
        return (sw, sh);
    }

    let dw = (bucket_w as u32).max(MIN_OUT_DIM);
    let raw_h = (u64::from(sh) * u64::from(dw)).div_ceil(u64::from(sw)) as u32;
    let even_h = raw_h.saturating_add(1) & !1;
    let dh = even_h.max(min_h).min(sh).max(MIN_OUT_DIM);
    (dw, dh)
}

/// Map shader [`ColorMatrix`] to ABI v5 `NSC_MATRIX_*` tag.
#[inline]
pub const fn color_matrix_to_abi(matrix: ColorMatrix) -> u8 {
    match matrix {
        ColorMatrix::Bt601 => crate::NSC_MATRIX_BT601,
        ColorMatrix::Bt709 => crate::NSC_MATRIX_BT709,
        ColorMatrix::Bt2020 => crate::NSC_MATRIX_BT2020,
        ColorMatrix::Identity | ColorMatrix::Mono => crate::NSC_MATRIX_UNKNOWN,
    }
}

fn create_codec_pipeline(
    codec: VkCodec,
    ctx: Arc<VkContext>,
) -> Result<Box<dyn CodecPipeline>, String> {
    match codec {
        VkCodec::H264 => Ok(Box::new(h264::H264VkDecoder::new(ctx)?)),
        VkCodec::H265 => Ok(Box::new(h265::H265VkDecoder::new(ctx)?)),
        VkCodec::Av1 => Ok(Box::new(av1::Av1VkDecoder::new(ctx)?)),
        VkCodec::Vp9 => Ok(Box::new(vp9::Vp9VkDecoder::new(ctx)?)),
    }
}

struct LiveState {
    // Drop order matches field order: destroy codec session, compute pipeline, and output
    // ring BEFORE dropping the final `Arc<VkContext>` (`vkDestroyDevice` + `vkDestroyInstance`).
    codec: Box<dyn CodecPipeline>,
    compute: ComputePipeline,
    output: OutputRing,
    ctx: Arc<VkContext>,
}

/// Top-level Vulkan Video decoder owning device context, codec pipeline, compute
/// YCbCr -> RGB converter, and zero-copy DMA-BUF output ring.
pub struct VkDecoder {
    codec_kind: VkCodec,
    render_dev: Option<u64>,
    node_path: Option<String>,
    export_dmabuf: bool,
    target: (u32, u32),
    flip_y: bool,
    allowed_modifiers: Option<Vec<u64>>,
    held_back: bool,
    note: String,
    last_err: String,
    live: Option<LiveState>,
}

impl VkDecoder {
    /// Open a Vulkan Video decoder for ABI codec ID `codec` (`VK_CODEC_*`) on optional DRM
    /// render node path `node` (e.g. `Some("/dev/dri/renderD128")`).
    pub fn open(codec: u32, node: Option<&str>) -> Result<Self, String> {
        let kind = VkCodec::from_abi_id(codec)
            .ok_or_else(|| format!("unknown Vulkan codec id {codec}"))?;
        Self::open_with_options(kind, None, node, false, false, None)
    }

    /// Open a Vulkan Video decoder with full configuration (supports `dev_t` node matching,
    /// Y-flip, initial DMA-BUF export, and external EGL modifier allowlists).
    pub fn open_with_options(
        codec: VkCodec,
        render_dev: Option<u64>,
        node: Option<&str>,
        export_dmabuf: bool,
        flip_y: bool,
        allowed_modifiers: Option<Vec<u64>>,
    ) -> Result<Self, String> {
        let mut dec = Self {
            codec_kind: codec,
            render_dev,
            node_path: node.filter(|s| !s.is_empty()).map(str::to_owned),
            export_dmabuf,
            target: (0, 0),
            flip_y,
            allowed_modifiers,
            held_back: false,
            note: String::new(),
            last_err: String::new(),
            live: None,
        };
        dec.ensure_live()?;
        Ok(dec)
    }

    #[inline]
    pub fn codec(&self) -> VkCodec {
        self.codec_kind
    }

    /// Set the target display size in pixels (`(0, 0)` disables downscaling).
    pub fn set_target(&mut self, width: u32, height: u32) {
        self.target = (width, height);
    }

    /// Enable or disable zero-copy DMA-BUF output export.
    pub fn set_export_dmabuf(&mut self, on: bool) -> Result<(), String> {
        self.export_dmabuf = on;
        self.held_back = false;
        self.note.clear();
        if let Some(live) = self.live.as_mut()
            && let Err(e) = live.output.set_export_dmabuf(on)
        {
            self.export_dmabuf = false;
            self.note = e.clone();
            self.last_err = e.clone();
            return Err(e);
        }
        Ok(())
    }

    /// Restrict DMA-BUF modifier selection to an allowlist (e.g. `eglQueryDmaBufModifiersEXT`).
    pub fn set_allowed_modifiers(&mut self, modifiers: Option<Vec<u64>>) {
        self.allowed_modifiers = modifiers.clone();
        if let Some(live) = self.live.as_mut() {
            live.output.set_allowed_modifiers(modifiers);
        }
    }

    /// Toggle vertical flip in the compute shader (`false` = top-left origin).
    pub fn set_flip_y(&mut self, flip: bool) {
        self.flip_y = flip;
    }

    /// Decode one encoded packet and invoke `on_frame` synchronously for each display-ready frame.
    pub fn decode(
        &mut self,
        data: &[u8],
        pts_us: i64,
        mut on_frame: impl FnMut(&crate::NscGpuFrame),
    ) -> Result<DecodeStatus, String> {
        if let Err(e) = self.ensure_live() {
            self.last_err = e.clone();
            return Err(e);
        }

        let mut pics: Vec<ReadyPicture> = Vec::with_capacity(2);
        let status = {
            let live = self.live.as_mut().unwrap();
            match live.codec.decode_packet(data, pts_us, &mut pics) {
                Ok(s) => s,
                Err(e) => {
                    self.last_err = e.clone();
                    return Err(e);
                }
            }
        };

        if let Err(e) = self.emit_pictures(&pics, &mut on_frame) {
            self.last_err = e.clone();
            return Err(e);
        }

        self.last_err.clear();
        Ok(status)
    }

    /// Flush all buffered reorder frames at end-of-stream and invoke `on_frame` for each.
    pub fn flush(&mut self, mut on_frame: impl FnMut(&crate::NscGpuFrame)) -> Result<(), String> {
        let Some(live) = self.live.as_mut() else {
            return Ok(());
        };
        let mut pics: Vec<ReadyPicture> = Vec::new();
        if let Err(e) = live.codec.flush(&mut pics) {
            self.last_err = e.clone();
            return Err(e);
        }
        if let Err(e) = self.emit_pictures(&pics, &mut on_frame) {
            self.last_err = e.clone();
            return Err(e);
        }
        self.last_err.clear();
        Ok(())
    }

    /// Reset decoder DPB and reorder queues for seek / loop discontinuity.
    pub fn reset(&mut self) -> Result<(), String> {
        let Some(live) = self.live.as_mut() else {
            return Ok(());
        };
        if let Err(e) = live.codec.reset() {
            self.last_err = e.clone();
            return Err(e);
        }
        self.last_err.clear();
        Ok(())
    }

    /// Return a compositor-held DMA-BUF release token to the output ring.
    pub fn release(&mut self, token: u64) {
        if let Some(live) = self.live.as_mut() {
            live.output.release(token);
        }
    }

    /// Idle memory trim:
    /// - `teardown_device == false` (soft idle): frees idle DMA-BUF ring buffers, staging,
    ///   and bitstream upload buffers while keeping compositor-held DMA-BUFs, `VkVideoSessionKHR`,
    ///   DPB surfaces, and `VkContext` intact for clean mid-GOP resume.
    /// - `teardown_device == true` (hard idle / pause): tears down codec session, compute
    ///   pipeline, output ring, `VkDevice`, and `VkInstance` for true 0 MiB VRAM, lazily
    ///   recreating on the next [`Self::decode`] call.
    pub fn idle(&mut self, teardown_device: bool) {
        if teardown_device {
            self.live = None;
            self.held_back = false;
        } else if let Some(live) = self.live.as_mut() {
            live.output.trim_free();
            live.codec.trim_idle();
        }
    }

    /// Whether frames are currently delivered in video memory (DMA-BUF), paired with any
    /// diagnostic note explaining why frames are coming through system memory.
    pub fn in_video_memory(&self) -> (bool, &str) {
        let export_on = self
            .live
            .as_ref()
            .map_or(self.export_dmabuf, |l| l.output.export_dmabuf());
        if export_on {
            if self.held_back {
                (false, "DMA-BUF output ring temporarily full")
            } else {
                (true, "")
            }
        } else {
            (false, &self.note)
        }
    }

    /// Most recent error message recorded by this decoder (empty when healthy).
    #[inline]
    pub fn last_error(&self) -> &str {
        &self.last_err
    }

    /// Live `DEVICE_LOCAL` `VkDeviceMemory` bytes currently allocated across the shared
    /// [`VkContext`] backing this decoder (`0` after hard teardown when this decoder is inactive).
    pub fn vram_bytes(&self) -> u64 {
        self.live.as_ref().map_or(0, |l| l.ctx.vram_bytes())
    }

    fn ensure_live(&mut self) -> Result<(), String> {
        if self.live.is_some() {
            return Ok(());
        }
        let ctx = VkContext::open(
            self.render_dev,
            self.node_path.as_deref(),
            self.codec_kind.codec_op(),
        )?;
        let codec = create_codec_pipeline(self.codec_kind, Arc::clone(&ctx))?;
        let compute = ComputePipeline::new(Arc::clone(&ctx))?;
        let export = self.export_dmabuf && ctx.supports_dmabuf_export();
        if self.export_dmabuf && !export {
            self.note = "Vulkan device lacks DMA-BUF external memory export".to_owned();
        }
        let output = OutputRing::new(Arc::clone(&ctx), export, self.allowed_modifiers.clone());
        self.live = Some(LiveState {
            codec,
            compute,
            output,
            ctx,
        });
        Ok(())
    }

    fn emit_pictures(
        &mut self,
        pics: &[ReadyPicture],
        on_frame: &mut impl FnMut(&crate::NscGpuFrame),
    ) -> Result<(), String> {
        for pic in pics {
            if pic.crop_w == 0 || pic.crop_h == 0 {
                if let Some(live) = self.live.as_mut() {
                    live.codec.finish_display(pic.target);
                }
                return Err("decoded picture has zero display dimensions".to_owned());
            }
            let (dst_w, dst_h) = compute_out_size((pic.crop_w, pic.crop_h), self.target);
            let req = ConvertRequest {
                target: pic.target,
                crop_x: pic.crop_x,
                crop_y: pic.crop_y,
                crop_w: pic.crop_w,
                crop_h: pic.crop_h,
                dst_w,
                dst_h,
                sub_x: pic.sub_x,
                sub_y: pic.sub_y,
                bit_depth: pic.bit_depth,
                full_range: pic.full_range,
                matrix: pic.matrix,
                siting: pic.siting,
                flip_y: self.flip_y,
            };

            let live = self.live.as_mut().unwrap();
            let outcome = {
                let Some(sess) = live.codec.session_mut() else {
                    live.codec.finish_display(pic.target);
                    return Err(
                        "codec emitted ReadyPicture without an active VideoSession".to_owned()
                    );
                };
                live.compute
                    .convert_to_output(sess, &mut live.output, &req, crate::next_buffer_id)
            };
            // Compute fence has already signaled; release display target immediately regardless of outcome.
            live.codec.finish_display(pic.target);

            let outcome = outcome?;
            self.held_back = outcome.held_back;
            if let Some(reason) = outcome.dmabuf_disabled_reason {
                self.export_dmabuf = false;
                self.note = reason;
            }

            let matrix_tag = color_matrix_to_abi(pic.matrix);
            let full_range_tag = u8::from(pic.full_range);
            let frame = match outcome.handle {
                OutputHandle::DmaBuf {
                    fd,
                    drm_fourcc,
                    modifier,
                    offset,
                    stride,
                    width,
                    height,
                    buffer_id,
                    token,
                } => crate::NscGpuFrame {
                    pts_us: pic.pts_us,
                    modifier,
                    token,
                    buffer_id,
                    plane0: null(),
                    plane1: null(),
                    width,
                    height,
                    kind: crate::NSC_KIND_DMABUF,
                    fourcc: drm_fourcc,
                    num_planes: 1,
                    fds: [fd, -1, -1, -1],
                    offsets: [offset, 0, 0, 0],
                    strides: [stride, 0, 0, 0],
                    matrix: matrix_tag,
                    full_range: full_range_tag,
                    _pad: [0, 0],
                },
                OutputHandle::Bgra {
                    stride,
                    width,
                    height,
                } => {
                    let slice = live.output.bgra_slice();
                    crate::NscGpuFrame {
                        pts_us: pic.pts_us,
                        modifier: 0,
                        token: 0,
                        buffer_id: 0,
                        plane0: slice.as_ptr(),
                        plane1: null(),
                        width,
                        height,
                        kind: crate::NSC_KIND_BGRA,
                        fourcc: 0,
                        num_planes: 1,
                        fds: [-1, -1, -1, -1],
                        offsets: [0, 0, 0, 0],
                        strides: [stride, 0, 0, 0],
                        matrix: matrix_tag,
                        full_range: full_range_tag,
                        _pad: [0, 0],
                    }
                }
            };
            on_frame(&frame);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_out_size_buckets_aspect_preserving_without_upscaling() {
        // Zero target disables downscaling.
        assert_eq!(compute_out_size((3840, 2160), (0, 0)), (3840, 2160));
        // 4K -> 1440p / 1080p / intermediate / small windows bucket cleanly to 128px multiples.
        assert_eq!(compute_out_size((3840, 2160), (2560, 1440)), (2560, 1440));
        assert_eq!(compute_out_size((3840, 2160), (2500, 1400)), (2560, 1440));
        assert_eq!(compute_out_size((3840, 2160), (2000, 1100)), (2048, 1152));
        assert_eq!(compute_out_size((3840, 2160), (1920, 1080)), (1920, 1080));
        assert_eq!(compute_out_size((3840, 2160), (800, 450)), (896, 504));
        // Tall portrait window still covers both axes without upscaling or distorting aspect.
        assert_eq!(compute_out_size((3840, 2160), (600, 1200)), (2176, 1224));
        // Never upscales when either axis is already <= target.
        assert_eq!(compute_out_size((1920, 1080), (1920, 1080)), (1920, 1080));
        assert_eq!(compute_out_size((640, 360), (1920, 1080)), (640, 360));
        assert_eq!(compute_out_size((1920, 1080), (600, 1200)), (1920, 1080));
        // Tiny targets clamp to one width bucket (or source size if smaller) with even height.
        assert_eq!(compute_out_size((3840, 2160), (4, 4)), (128, 72));
        assert_eq!(compute_out_size((128, 128), (4, 4)), (128, 128));
    }

    #[test]
    fn codec_abi_mapping_and_matrix_tags_match_abi_v5() {
        assert_eq!(
            VkCodec::from_abi_id(crate::VK_CODEC_H264),
            Some(VkCodec::H264)
        );
        assert_eq!(
            VkCodec::from_abi_id(crate::VK_CODEC_HEVC),
            Some(VkCodec::H265)
        );
        assert_eq!(
            VkCodec::from_abi_id(crate::VK_CODEC_VP9),
            Some(VkCodec::Vp9)
        );
        assert_eq!(
            VkCodec::from_abi_id(crate::VK_CODEC_AV1),
            Some(VkCodec::Av1)
        );
        assert_eq!(VkCodec::from_abi_id(99), None);

        assert_eq!(
            color_matrix_to_abi(ColorMatrix::Bt601),
            crate::NSC_MATRIX_BT601
        );
        assert_eq!(
            color_matrix_to_abi(ColorMatrix::Bt709),
            crate::NSC_MATRIX_BT709
        );
        assert_eq!(
            color_matrix_to_abi(ColorMatrix::Bt2020),
            crate::NSC_MATRIX_BT2020
        );
        assert_eq!(
            color_matrix_to_abi(ColorMatrix::Identity),
            crate::NSC_MATRIX_UNKNOWN
        );
        assert_eq!(
            color_matrix_to_abi(ColorMatrix::Mono),
            crate::NSC_MATRIX_UNKNOWN
        );
    }
}
