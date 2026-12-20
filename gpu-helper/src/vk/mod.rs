//! Vulkan Video (`VK_KHR_video_decode_queue`) stateless hardware video decoder
//! with compute YCbCr -> RGB conversion and zero-copy DMA-BUF export.

pub use vk_core::{compute, device, output, session, shader, vp9_parser};

mod av1;
mod h264;
mod h265;
mod vp9;

use std::collections::VecDeque;
use std::ptr::null;
use std::sync::Arc;

use compute::{ComputePipeline, ConvertRequest};
use device::VkContext;
use output::{OutputHandle, OutputRing};
use session::{DisplayTarget, VideoSession};
use shader::{ChromaSiting, ColorMatrix};

/// Minimum downscaled output dimension when shrinking toward `target` (matches `vaapi.rs`).
pub const MIN_OUT_DIM: u32 = 16;
/// Width bucket granularity in pixels for downscaling (matches 64-byte GPU GOB/cache pitch
/// and divides standard widths 640/960/1280/1920/2560/3840 without excessive resize churn).
pub const OUT_BUCKET: u32 = 64;
/// Height bucket granularity in pixels (32 divides 1440, 640, 1408, 960, 480 and matches
/// vertical GPU block-linear tile height while keeping resize churn low).
pub const OUT_BUCKET_H: u32 = 32;

/// Supported Vulkan Video decode codecs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VkCodec {
    H264,
    H265,
    Vp9,
    Av1,
}

impl VkCodec {
    /// Convert ABI v7 `VK_CODEC_*` constant to [`VkCodec`].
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
    /// Monotonic per-codec decoded picture identity (`0` = untracked / never deduplicate).
    /// `vp9` and `av1` assign a fresh non-zero ID on each newly decoded frame and reuse the
    /// referenced slot's ID on `show_existing_frame` so [`VkDecoder`] can skip redundant GPU
    /// copy/compute and compositor damage when the same surface is already displayed.
    pub picture_id: u64,
    /// `true` when this picture comes from VP9/AV1 `show_existing_frame`.
    pub is_show_existing: bool,
}

/// How many queued [`ReadyPicture`]s [`VkDecoder`] must convert and release
/// (`finish_display`) before resuming a paused codec step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DrainKind {
    /// Convert one oldest queued picture to relieve DPB slot pressure.
    One,
    /// Convert all queued pictures before destroying/recreating `VideoSession` (DRC).
    All,
}

/// Internal step result returned by per-codec [`CodecPipeline`] implementations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum CodecStep {
    /// Packet/deferred chunk decoded cleanly (zero or more frames pushed into `out`).
    Ok,
    /// More bitstream data is needed before a frame can be produced.
    NeedMoreData,
    /// Codec paused to avoid overwriting a pending display target or destroying an
    /// active `VideoSession`; remaining input is queued internally and resumed via
    /// [`CodecPipeline::continue_deferred`] after [`VkDecoder`] drains `DrainKind`.
    NeedDrain(DrainKind),
    /// Stream profile, bit depth, format, or resolution is unsupported by Vulkan Video,
    /// carrying a human-readable diagnostic reason.
    Unsupported(String),
}

/// Per-codec stateless Vulkan Video decoder implemented by `h264`, `h265`, `av1`, and `vp9`.
pub(crate) trait CodecPipeline: Send {
    /// Parse and decode one encoded access unit / packet, pushing display-ready pictures
    /// in presentation order into `out`.
    fn decode_packet(
        &mut self,
        data: &[u8],
        pts_us: i64,
        out: &mut Vec<ReadyPicture>,
    ) -> Result<CodecStep, String>;

    /// Resume unconsumed deferred input saved when a previous call returned
    /// [`CodecStep::NeedDrain`].
    fn continue_deferred(&mut self, out: &mut Vec<ReadyPicture>) -> Result<CodecStep, String>;

    /// Whether unconsumed deferred input is queued inside this codec.
    fn has_deferred(&self) -> bool;

    /// Drain all buffered reorder pictures in presentation order into `out` (EOS).
    fn flush(&mut self, out: &mut Vec<ReadyPicture>) -> Result<CodecStep, String>;

    /// Reset DPB and reorder queues for a seek / discontinuity while keeping the
    /// `VkVideoSessionKHR` alive (issues `RESET_BIT` when a session exists).
    fn reset(&mut self) -> Result<(), String>;

    /// Borrow the active [`VideoSession`] once created from stream headers.
    fn session_mut(&mut self) -> Option<&mut VideoSession>;

    /// Called immediately after `ComputePipeline` finishes reading `target` (compute fence
    /// already waited, pipeline not poisoned), so the codec can recycle `AuxDst` or
    /// unreferenced DPB slots.
    fn finish_display(&mut self, target: DisplayTarget);

    /// Release transient scratch memory during soft idle (`idle(false)`), keeping the
    /// `VkVideoSessionKHR` and active DPB state intact for mid-GOP resume.
    fn trim_idle(&mut self) {
        if let Some(sess) = self.session_mut() {
            sess.trim_idle();
        }
    }
}

/// Compute one axis of independent-axis downscaling with bucket alignment and exact even
/// power-of-2 snap (`s >> k`), never upscaling past `s`.
fn compute_axis_out(s: u32, t: u32, bucket: u32) -> u32 {
    let min_d = t.max(MIN_OUT_DIM);
    if s <= min_d {
        return s;
    }
    let bucket_d = min_d.div_ceil(bucket).saturating_mul(bucket).min(s);
    // Snap to the smallest exact even power-of-2 downscale `s >> k` still covering `min_d`
    // whenever it does not exceed `bucket_d` (e.g. 1920x1080 -> 960x540, 1080x1920 -> 540x960).
    let mut best = bucket_d;
    let mut k = 1u32;
    while k <= 6 {
        let shifted = s >> k;
        if shifted < min_d {
            break;
        }
        if (shifted & 1) == 0 && (shifted << k) == s && shifted <= best {
            best = shifted;
        }
        k += 1;
    }
    if best < s && (best & 1) != 0 {
        best = best.saturating_add(1).min(s);
    }
    best.max(MIN_OUT_DIM).min(s)
}

/// Compute independent-axis bucketed output dimensions covering `target` without ever
/// upscaling (`OUT_BUCKET = 64` width, `OUT_BUCKET_H = 32` height, plus exact even
/// power-of-2 snap). Matches `shim/paint.cpp` stretching directly onto the window box.
pub fn compute_out_size(src: (u32, u32), target: (u32, u32)) -> (u32, u32) {
    let (sw, sh) = (src.0.max(1), src.1.max(1));
    let (tw, th) = target;
    if tw == 0 || th == 0 {
        return (sw, sh);
    }
    (
        compute_axis_out(sw, tw, OUT_BUCKET),
        compute_axis_out(sh, th, OUT_BUCKET_H),
    )
}

/// Compute Vulkan Video output dimensions with the `QF 3` direct-copy NV12 snap guard.
///
/// When `pic` is eligible for zero-compute 8-bit 4:2:0 NV12 `vkCmdCopyImage` (`nv12_enabled`,
/// 8-bit 4:2:0, non-Identity/non-Mono, `!flip_y`, even crop) and the requested downscale
/// ratio is `<= 1.5x` (`sw * sh * 2 <= dw * dh * 3`, covering 1:1 as well as e.g.
/// `2560x1920 -> 2560x1440` at 1.33x where GLES 1-tap `GL_LINEAR` downscales for free),
/// snaps `(dw, dh)` back to `(sw, sh)` so the stream stays on 0%-SM `QF 3` direct copy.
/// Shrinks `> 1.5x` (e.g. 4K -> 1440p at 2.25x) and all 10-bit streams stay on `QF 2`
/// 8-bit NV12 compute downscale.
pub fn compute_vk_out_size(
    pic: &ReadyPicture,
    target: (u32, u32),
    flip_y: bool,
    nv12_enabled: bool,
) -> (u32, u32) {
    let sw = pic.crop_w.max(1);
    let sh = pic.crop_h.max(1);
    let (dw, dh) = compute_out_size((sw, sh), target);
    if (dw, dh) == (sw, sh) {
        return (sw, sh);
    }
    let eligible_for_direct_copy = nv12_enabled
        && pic.bit_depth == 8
        && pic.sub_x == 2
        && pic.sub_y == 2
        && !matches!(pic.matrix, ColorMatrix::Identity | ColorMatrix::Mono)
        && !flip_y
        && sw >= 2
        && sh >= 2
        && (sw & 1) == 0
        && (sh & 1) == 0
        && (pic.crop_x & 1) == 0
        && (pic.crop_y & 1) == 0;
    if eligible_for_direct_copy
        && (u64::from(sw) * u64::from(sh)).saturating_mul(2)
            <= (u64::from(dw) * u64::from(dh)).saturating_mul(3)
    {
        return (sw, sh);
    }
    (dw, dh)
}

/// Map shader [`ColorMatrix`] to ABI v7 `NSC_MATRIX_*` tag.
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
    // Drop order matches field order: destroy compute pipeline first (waits for in-flight
    // compute work / checks poison), then output ring (exported DMA-BUF images), then codec
    // session (`VkVideoSessionParametersKHR` + `VideoSession`), and finally `Arc<VkContext>`
    // (`vkDestroyDevice` + `vkDestroyInstance`).
    compute: ComputePipeline,
    output: OutputRing,
    codec: Box<dyn CodecPipeline>,
    ctx: Arc<VkContext>,
}

/// Maximum drain-and-resume iterations allowed inside a single `decode` or `flush` call.
const MAX_DRAIN_ITERS: usize = 64;

/// Identity of the most recently emitted DMA-BUF / `OPAQUE_FD` display picture so
/// duplicate VP9/AV1 `show_existing_frame` packets targeting the same decoded surface
/// at the same output geometry skip redundant GPU copy/compute and compositor damage.
///
/// Tracked exclusively for paced [`VkDecoder::convert_next`] frames backed by a live
/// compositor release `token != 0` (CPU BGRA frames are deduplicated downstream by
/// `VideoSource` with full visibility into late-drops and republish state).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DisplayedPicture {
    picture_id: u64,
    target: DisplayTarget,
    crop: (u32, u32, u32, u32),
    dst: (u32, u32),
    export_dmabuf: bool,
    flip_y: bool,
    /// Non-zero compositor-held DMA-BUF / `OPAQUE_FD` release token.
    /// Cleared on [`VkDecoder::release`] so a frame dropped before display (e.g. late drop)
    /// never causes a subsequent `show_existing_frame` to be skipped.
    token: u64,
}

impl DisplayedPicture {
    #[inline]
    fn matches_show_existing(
        &self,
        pic: &ReadyPicture,
        dst: (u32, u32),
        export_dmabuf: bool,
        flip_y: bool,
    ) -> bool {
        self.token != 0
            && pic.is_show_existing
            && pic.picture_id != 0
            && self.picture_id == pic.picture_id
            && self.target == pic.target
            && self.crop == (pic.crop_x, pic.crop_y, pic.crop_w, pic.crop_h)
            && self.dst == dst
            && self.export_dmabuf == export_dmabuf
            && self.flip_y == flip_y
    }
}

/// Top-level Vulkan Video decoder owning device context, codec pipeline, compute
/// YCbCr -> RGB/NV12 converter, pace-before-convert DPB ready queue, and zero-copy
/// DMA-BUF / `OPAQUE_FD` output ring.
pub struct VkDecoder {
    codec_kind: VkCodec,
    render_dev: Option<u64>,
    node_path: Option<String>,
    export_dmabuf: bool,
    target: (u32, u32),
    flip_y: bool,
    allowed_modifiers: Option<Vec<u64>>,
    nv12_modifiers: Vec<u64>,
    gl_uuids: Option<([u8; 16], Vec<[u8; 16]>)>,
    ready: VecDeque<ReadyPicture>,
    last_displayed: Option<DisplayedPicture>,
    pending_evicted: Vec<u64>,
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
            nv12_modifiers: Vec::new(),
            gl_uuids: None,
            ready: VecDeque::with_capacity(8),
            last_displayed: None,
            pending_evicted: Vec::new(),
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

    /// Enable or disable zero-copy DMA-BUF / `OPAQUE_FD` output export.
    pub fn set_export_dmabuf(&mut self, on: bool) -> Result<(), String> {
        self.export_dmabuf = on;
        self.last_displayed = None;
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
        if self.allowed_modifiers != modifiers {
            self.last_displayed = None;
        }
        self.allowed_modifiers = modifiers.clone();
        if let Some(live) = self.live.as_mut() {
            live.output.set_allowed_modifiers(modifiers);
        }
    }

    /// Supply compositor-supported shared `R8`/`GR88` DRM format modifiers to enable
    /// 2-plane tiled NV12 DMA-BUF output (`DRM_FORMAT_NV12`). An empty slice disables it.
    pub fn set_nv12_modifiers(&mut self, mods: &[u64]) {
        if self.nv12_modifiers.as_slice() != mods {
            self.last_displayed = None;
        }
        self.nv12_modifiers = mods.to_vec();
        if let Some(live) = self.live.as_mut() {
            live.output.set_nv12_modifiers(mods);
        }
    }

    /// Supply compositor OpenGL driver + device UUIDs (`GL_DRIVER_UUID_EXT` /
    /// `GL_DEVICE_UUID_EXT`) to enable zero-scratch `OPAQUE_FD` `VK_IMAGE_TILING_OPTIMAL`
    /// 2-plane NV12 export via `GL_EXT_memory_object_fd` when matching the Vulkan device.
    pub fn set_gl_uuids(&mut self, driver: &[u8; 16], devices: &[[u8; 16]]) {
        let next = (*driver, devices.to_vec());
        if self.gl_uuids.as_ref() != Some(&next) {
            self.last_displayed = None;
            self.gl_uuids = Some(next);
        }
        if let Some(live) = self.live.as_mut() {
            live.output.set_gl_uuids(driver, devices);
        }
    }

    /// Whether 2-plane NV12 (DMA-BUF or `OPAQUE_FD`) output is active on the output ring.
    #[inline]
    pub fn nv12_enabled(&self) -> bool {
        self.live.as_ref().is_some_and(|l| l.output.nv12_enabled())
    }

    /// Peek the PTS (in microseconds) of the oldest decoded picture waiting in the DPB
    /// ready queue without running compute conversion.
    #[inline]
    pub fn next_ready_pts(&self) -> Option<i64> {
        self.ready.front().map(|p| p.pts_us)
    }

    /// Convert the single oldest queued DPB picture into the output ring and invoke
    /// `on_frame` synchronously. Returns `Ok(true)` if a frame was emitted, `Ok(false)`
    /// if the ready queue was empty or the picture was an unchanged duplicate
    /// `show_existing_frame` skipped without GPU work.
    pub fn convert_next(
        &mut self,
        mut on_frame: impl FnMut(&crate::NscGpuFrame),
    ) -> Result<bool, String> {
        let Some(pic) = self.ready.pop_front() else {
            return Ok(false);
        };
        let emitted = match self.convert_one(pic, true, &mut on_frame) {
            Ok(emitted) => emitted,
            Err(e) => {
                self.last_err = e.clone();
                return Err(e);
            }
        };
        self.last_err.clear();
        Ok(emitted)
    }

    /// Drop the single oldest queued DPB picture without GPU copy, compute, or
    /// `OutputRing` allocation, releasing its DPB / `AuxDst` display lease immediately.
    ///
    /// Used for `fps` capping and late-frame drops. Leaves `self.last_displayed`
    /// untouched because the compositor's currently presented frame did not change.
    /// Returns `Ok(true)` if a picture was dropped, `Ok(false)` if the ready queue was empty.
    pub fn drop_next(&mut self) -> Result<bool, String> {
        let Some(pic) = self.ready.pop_front() else {
            return Ok(false);
        };
        let Some(live) = self.live.as_mut() else {
            let err = "Vulkan Video decoder is not active".to_owned();
            self.last_err = err.clone();
            return Err(err);
        };
        let poisoned =
            live.compute.is_poisoned() || live.codec.session_mut().is_some_and(|s| s.is_poisoned());
        if poisoned {
            let err = "Vulkan pipeline poisoned after fence timeout or device loss".to_owned();
            self.last_err = err.clone();
            return Err(err);
        }
        live.codec.finish_display(pic.target);
        self.last_err.clear();
        Ok(true)
    }

    /// Drain evicted DMA-BUF `buffer_id`s whose backing images were destroyed, trimmed, or
    /// resized so the compositor shim can drop pinned `EGLImageKHR` textures immediately.
    pub fn take_evicted(&mut self) -> Vec<u64> {
        let mut out = std::mem::take(&mut self.pending_evicted);
        if let Some(live) = self.live.as_mut() {
            out.extend(live.output.take_evicted());
        }
        out
    }

    /// Decode one encoded packet into the DPB ready queue without eager compute conversion.
    ///
    /// Only converts queued pictures immediately via `on_frame` when DPB slot pressure or
    /// a mid-stream DRC session recreation requires draining pending display targets first.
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
        let mut step = {
            let Some(live) = self.live.as_mut() else {
                let err = "Vulkan Video decoder not live after ensure_live".to_owned();
                self.last_err = err.clone();
                return Err(err);
            };
            match live.codec.decode_packet(data, pts_us, &mut pics) {
                Ok(s) => s,
                Err(e) => {
                    self.last_err = e.clone();
                    return Err(e);
                }
            }
        };
        self.ready.extend(pics.drain(..));

        let mut drained_any = false;
        let mut iters = 0usize;
        while let CodecStep::NeedDrain(kind) = step {
            iters += 1;
            if iters > MAX_DRAIN_ITERS {
                let err = "Vulkan Video codec exceeded DPB drain iterations".to_owned();
                self.last_err = err.clone();
                return Err(err);
            }
            if let Err(e) = self.drain_ready(kind, &mut on_frame) {
                self.last_err = e.clone();
                return Err(e);
            }
            drained_any = true;

            step = {
                let Some(live) = self.live.as_mut() else {
                    let err = "Vulkan Video decoder missing live state during drain".to_owned();
                    self.last_err = err.clone();
                    return Err(err);
                };
                match live.codec.continue_deferred(&mut pics) {
                    Ok(s) => s,
                    Err(e) => {
                        self.last_err = e.clone();
                        return Err(e);
                    }
                }
            };
            self.ready.extend(pics.drain(..));
        }

        match step {
            CodecStep::Ok => {
                self.last_err.clear();
                Ok(DecodeStatus::Ok)
            }
            CodecStep::NeedMoreData => {
                self.last_err.clear();
                if drained_any || !self.ready.is_empty() {
                    Ok(DecodeStatus::Ok)
                } else {
                    Ok(DecodeStatus::NeedMoreData)
                }
            }
            CodecStep::Unsupported(reason) => {
                self.last_err = reason;
                Ok(DecodeStatus::Unsupported)
            }
            CodecStep::NeedDrain(_) => unreachable!("loop exits only on non-NeedDrain step"),
        }
    }

    /// Flush deferred packet tails and buffered reorder pictures into the DPB ready queue
    /// at end-of-stream without eager compute conversion.
    ///
    /// Flushed pictures remain in `self.ready` for paced [`Self::convert_next`] /
    /// [`Self::drop_next`]; `on_frame` is only invoked if a deferred mid-stream DRC or
    /// DPB-slot stall forces draining queued display targets before codec flush can finish.
    pub fn flush(&mut self, mut on_frame: impl FnMut(&crate::NscGpuFrame)) -> Result<(), String> {
        if self.live.is_none() {
            self.ready.clear();
            return Ok(());
        }

        let mut pics: Vec<ReadyPicture> = Vec::new();
        let mut completed = false;
        for _ in 0..MAX_DRAIN_ITERS {
            let has_deferred = self.live.as_ref().is_some_and(|l| l.codec.has_deferred());
            let step = {
                let Some(live) = self.live.as_mut() else {
                    completed = true;
                    break;
                };
                let res = if has_deferred {
                    live.codec.continue_deferred(&mut pics)
                } else {
                    live.codec.flush(&mut pics)
                };
                match res {
                    Ok(s) => s,
                    Err(e) => {
                        self.last_err = e.clone();
                        return Err(e);
                    }
                }
            };
            self.ready.extend(pics.drain(..));

            match step {
                CodecStep::NeedDrain(kind) => {
                    if let Err(e) = self.drain_ready(kind, &mut on_frame) {
                        self.last_err = e.clone();
                        return Err(e);
                    }
                }
                CodecStep::Unsupported(reason) => {
                    self.last_err = reason;
                    return Ok(());
                }
                CodecStep::Ok | CodecStep::NeedMoreData => {
                    let still_deferred = self.live.as_ref().is_some_and(|l| l.codec.has_deferred());
                    if has_deferred || still_deferred {
                        continue;
                    }
                    completed = true;
                    break;
                }
            }
        }

        if !completed {
            let err = "Vulkan Video flush exceeded DPB drain iterations".to_owned();
            self.last_err = err.clone();
            return Err(err);
        }

        self.last_err.clear();
        Ok(())
    }

    /// Reset decoder DPB, ready queue, and reorder queues for seek / loop discontinuity.
    pub fn reset(&mut self) -> Result<(), String> {
        self.ready.clear();
        self.last_displayed = None;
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

    /// Return a compositor-held DMA-BUF / `OPAQUE_FD` release token to the output ring.
    pub fn release(&mut self, token: u64) {
        if self.last_displayed.is_some_and(|d| d.token == token) {
            self.last_displayed = None;
        }
        if let Some(live) = self.live.as_mut() {
            live.output.release(token);
        }
    }

    /// Idle memory trim:
    /// - `teardown_device == false` (soft idle): frees idle DMA-BUF ring buffers, staging,
    ///   and bitstream upload buffers while keeping compositor-held DMA-BUFs, `VkVideoSessionKHR`,
    ///   DPB surfaces, and `VkContext` intact for clean mid-GOP resume.
    /// - `teardown_device == true` (hard idle / pause): tears down compute pipeline, output
    ///   ring, codec session, `VkDevice`, and `VkInstance` for true 0 MiB VRAM, lazily
    ///   recreating on the next [`Self::decode`] call.
    pub fn idle(&mut self, teardown_device: bool) {
        if teardown_device {
            self.ready.clear();
            self.last_displayed = None;
            if let Some(live) = self.live.as_mut() {
                if live.compute.is_poisoned()
                    || live.codec.session_mut().is_some_and(|s| s.is_poisoned())
                {
                    live.ctx.wait_device_idle();
                } else {
                    live.ctx.wait_compute_queue_idle();
                }
                live.output.teardown_all();
                self.pending_evicted.extend(live.output.take_evicted());
            }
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

    /// Most recent error or unsupported-stream diagnostic message recorded by this decoder.
    #[inline]
    pub fn last_error(&self) -> &str {
        &self.last_err
    }

    /// Detailed reason recorded when the stream returned [`DecodeStatus::Unsupported`].
    #[inline]
    pub fn unsupported_reason(&self) -> &str {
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
        let export =
            self.export_dmabuf && (ctx.supports_dmabuf_export() || ctx.supports_opaque_fd_export());
        if self.export_dmabuf && !export {
            self.note = "Vulkan device lacks DMA-BUF/OPAQUE_FD external memory export".to_owned();
        }
        let mut output = OutputRing::new(Arc::clone(&ctx), export, self.allowed_modifiers.clone());
        if !self.nv12_modifiers.is_empty() {
            output.set_nv12_modifiers(&self.nv12_modifiers);
        }
        if let Some((ref driver, ref devices)) = self.gl_uuids {
            output.set_gl_uuids(driver, devices);
        }
        self.live = Some(LiveState {
            compute,
            output,
            codec,
            ctx,
        });
        Ok(())
    }

    fn drain_ready(
        &mut self,
        kind: DrainKind,
        on_frame: &mut impl FnMut(&crate::NscGpuFrame),
    ) -> Result<(), String> {
        match kind {
            DrainKind::One => {
                let Some(pic) = self.ready.pop_front() else {
                    return Err(
                        "Vulkan Video codec requested DPB drain with empty ready queue".to_owned(),
                    );
                };
                let _ = self.convert_one(pic, false, on_frame)?;
                Ok(())
            }
            DrainKind::All => {
                while let Some(pic) = self.ready.pop_front() {
                    let _ = self.convert_one(pic, false, on_frame)?;
                }
                Ok(())
            }
        }
    }

    fn convert_one(
        &mut self,
        pic: ReadyPicture,
        allow_dedup: bool,
        on_frame: &mut impl FnMut(&crate::NscGpuFrame),
    ) -> Result<bool, String> {
        let Some(live) = self.live.as_mut() else {
            return Err("Vulkan Video decoder is not active".to_owned());
        };
        let session_poisoned = live.codec.session_mut().is_some_and(|s| s.is_poisoned());
        if live.compute.is_poisoned() || session_poisoned {
            return Err("Vulkan pipeline poisoned after fence timeout or device loss".to_owned());
        }
        if pic.crop_w == 0 || pic.crop_h == 0 {
            live.codec.finish_display(pic.target);
            return Err("decoded picture has zero display dimensions".to_owned());
        }
        let (dst_w, dst_h) =
            compute_vk_out_size(&pic, self.target, self.flip_y, live.output.nv12_enabled());
        let export_active = live.output.export_dmabuf();
        if allow_dedup
            && self.last_displayed.is_some_and(|d| {
                d.matches_show_existing(&pic, (dst_w, dst_h), export_active, self.flip_y)
            })
        {
            live.codec.finish_display(pic.target);
            return Ok(false);
        }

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

        let outcome = {
            let Some(sess) = live.codec.session_mut() else {
                live.codec.finish_display(pic.target);
                self.last_displayed = None;
                return Err("codec emitted ReadyPicture without an active VideoSession".to_owned());
            };
            live.compute
                .convert_to_output(sess, &mut live.output, &req, crate::next_buffer_id)
        };
        // Only release the DPB/AuxDst target when neither compute nor the decode session
        // timed out or lost the device; if poisoned, the GPU may still read `pic.target`.
        let poisoned =
            live.compute.is_poisoned() || live.codec.session_mut().is_some_and(|s| s.is_poisoned());
        if !poisoned {
            live.codec.finish_display(pic.target);
        }

        let outcome = match outcome {
            Ok(o) => o,
            Err(e) => {
                self.last_displayed = None;
                return Err(e);
            }
        };
        self.held_back = outcome.held_back;
        if let Some(reason) = outcome.dmabuf_disabled_reason {
            self.export_dmabuf = false;
            self.note = reason;
        }

        let matrix_tag = color_matrix_to_abi(pic.matrix);
        let range_tag = if pic.full_range {
            crate::NSC_RANGE_FULL
        } else {
            crate::NSC_RANGE_LIMITED
        };
        let frame = match outcome.handle {
            OutputHandle::DmaBuf {
                fds,
                offsets,
                strides,
                num_planes,
                drm_fourcc,
                modifier,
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
                num_planes,
                fds,
                offsets,
                strides,
                color_matrix: matrix_tag,
                color_range: range_tag,
                _pad: [0, 0],
            },
            OutputHandle::OpaqueFd {
                fds,
                offsets,
                alloc_sizes,
                dedicated,
                drm_fourcc,
                width,
                height,
                buffer_id,
                token,
            } => crate::NscGpuFrame {
                pts_us: pic.pts_us,
                modifier: u64::from(dedicated),
                token,
                buffer_id,
                plane0: null(),
                plane1: null(),
                width,
                height,
                kind: crate::NSC_KIND_OPAQUE_FD,
                fourcc: drm_fourcc,
                num_planes: 2,
                fds: [fds[0], fds[1], -1, -1],
                offsets: [offsets[0], offsets[1], 0, 0],
                strides: [alloc_sizes[0], alloc_sizes[1], 0, 0],
                color_matrix: matrix_tag,
                color_range: range_tag,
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
                    color_matrix: matrix_tag,
                    color_range: range_tag,
                    _pad: [0, 0],
                }
            }
        };
        let export_after = live.output.export_dmabuf();
        on_frame(&frame);
        self.last_displayed =
            if allow_dedup && !outcome.held_back && pic.picture_id != 0 && frame.token != 0 {
                Some(DisplayedPicture {
                    picture_id: pic.picture_id,
                    target: pic.target,
                    crop: (pic.crop_x, pic.crop_y, pic.crop_w, pic.crop_h),
                    dst: (dst_w, dst_h),
                    export_dmabuf: export_after,
                    flip_y: self.flip_y,
                    token: frame.token,
                })
            } else {
                None
            };
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_ready_pic(w: u32, h: u32) -> ReadyPicture {
        ReadyPicture {
            target: DisplayTarget::DpbSlot(0),
            pts_us: 0,
            crop_x: 0,
            crop_y: 0,
            crop_w: w,
            crop_h: h,
            sub_x: 2,
            sub_y: 2,
            bit_depth: 8,
            full_range: false,
            matrix: ColorMatrix::Bt709,
            siting: ChromaSiting::Left,
            picture_id: 1,
            is_show_existing: false,
        }
    }

    #[test]
    fn compute_out_size_independent_axis_64px_with_pow2_snap() {
        // Zero target disables downscaling.
        assert_eq!(compute_out_size((3840, 2160), (0, 0)), (3840, 2160));
        assert_eq!(compute_out_size((3840, 2160), (1920, 0)), (3840, 2160));
        // Standard 4K -> 1440p / 1080p / tall half-1440p / small windows.
        assert_eq!(compute_out_size((3840, 2160), (2560, 1440)), (2560, 1440));
        assert_eq!(compute_out_size((3840, 2160), (2500, 1400)), (2560, 1408));
        assert_eq!(compute_out_size((3840, 2160), (1920, 1080)), (1920, 1080));
        assert_eq!(compute_out_size((3840, 2160), (1279, 1400)), (1280, 1408));
        assert_eq!(compute_out_size((3840, 2160), (1281, 720)), (1344, 736));
        // Independent-axis shrinks non-matching aspect ratios without distorting up.
        assert_eq!(compute_out_size((2560, 1920), (2560, 1440)), (2560, 1440));
        assert_eq!(compute_out_size((1080, 1920), (1279, 614)), (1080, 640));
        assert_eq!(compute_out_size((1920, 1080), (600, 1200)), (640, 1080));
        // Exact power-of-2 snap avoids rounding bloat (e.g. 960x540, 540x960, 1280x720).
        assert_eq!(compute_out_size((1920, 1080), (960, 540)), (960, 540));
        assert_eq!(compute_out_size((1920, 1080), (950, 530)), (960, 540));
        assert_eq!(compute_out_size((1080, 1920), (530, 940)), (540, 960));
        assert_eq!(compute_out_size((2560, 1440), (1280, 720)), (1280, 720));
        // Never upscales.
        assert_eq!(compute_out_size((1920, 1080), (1920, 1080)), (1920, 1080));
        assert_eq!(compute_out_size((640, 360), (1920, 1080)), (640, 360));
        // Tiny targets clamp cleanly and stay even when downscaled.
        let (tw, th) = compute_out_size((3840, 2160), (4, 4));
        assert!((MIN_OUT_DIM..=64).contains(&tw) && (tw & 1) == 0);
        assert!((MIN_OUT_DIM..=32).contains(&th) && (th & 1) == 0);
        assert_eq!(compute_out_size((128, 128), (4, 4)), (16, 16));
    }

    #[test]
    fn compute_vk_out_size_1to1_copy_snap_guard() {
        let pic = sample_ready_pic(1920, 1080);
        // Near-native 1850x1040 -> 1856x1056 (1.06x <= 1.5x): snaps to 1920x1080 for 0% SM copy.
        assert_eq!(
            compute_vk_out_size(&pic, (1850, 1040), false, true),
            (1920, 1080)
        );
        // Mild shrink 1700x950 -> 1728x960 (1.25x <= 1.5x): snaps to 1920x1080 for QF 3 copy.
        assert_eq!(
            compute_vk_out_size(&pic, (1700, 950), false, true),
            (1920, 1080)
        );
        // Teto 2560x1920 -> 2560x1440 (1.333x <= 1.5x): snaps to 2560x1920 for 0% SM QF 3 copy.
        let teto = sample_ready_pic(2560, 1920);
        assert_eq!(
            compute_vk_out_size(&teto, (2560, 1440), false, true),
            (2560, 1920)
        );
        // Heavy shrinks (> 1.5x) stay on QF 2 compute downscale to save VRAM.
        assert_eq!(
            compute_vk_out_size(&pic, (1279, 614), false, true),
            (1280, 640)
        );
        let uhd = sample_ready_pic(3840, 2160);
        assert_eq!(
            compute_vk_out_size(&uhd, (2560, 1440), false, true),
            (2560, 1440)
        );
        let portrait = sample_ready_pic(1080, 1920);
        assert_eq!(
            compute_vk_out_size(&portrait, (1279, 614), false, true),
            (1080, 640)
        );
        // When NV12 direct copy is unavailable or ineligible, never snap back to native.
        assert_eq!(
            compute_vk_out_size(&teto, (2560, 1440), false, false),
            (2560, 1440)
        );
        assert_eq!(
            compute_vk_out_size(&pic, (1850, 1040), false, false),
            (1856, 1056)
        );
        assert_eq!(
            compute_vk_out_size(&pic, (1850, 1040), true, true),
            (1856, 1056)
        );
        let mut p10 = teto;
        p10.bit_depth = 10;
        assert_eq!(
            compute_vk_out_size(&p10, (2560, 1440), false, true),
            (2560, 1440)
        );
        let mut odd_crop = pic;
        odd_crop.crop_x = 1;
        assert_eq!(
            compute_vk_out_size(&odd_crop, (1850, 1040), false, true),
            (1856, 1056)
        );
        let mut mono = pic;
        mono.matrix = ColorMatrix::Mono;
        assert_eq!(
            compute_vk_out_size(&mono, (1850, 1040), false, true),
            (1856, 1056)
        );
        let mut yuv444 = pic;
        yuv444.sub_x = 1;
        yuv444.sub_y = 1;
        assert_eq!(
            compute_vk_out_size(&yuv444, (1850, 1040), false, true),
            (1856, 1056)
        );
    }

    #[test]
    fn displayed_picture_dedup_guards_duplicate_show_existing_only() {
        let mut pic = sample_ready_pic(1920, 1080);
        pic.picture_id = 42;
        pic.is_show_existing = true;
        let displayed = DisplayedPicture {
            picture_id: 42,
            target: DisplayTarget::DpbSlot(0),
            crop: (0, 0, 1920, 1080),
            dst: (1920, 1080),
            export_dmabuf: true,
            flip_y: false,
            token: 7,
        };
        assert!(displayed.matches_show_existing(&pic, (1920, 1080), true, false));
        // Token-less CPU BGRA fallback (token == 0) must never suppress show_existing_frame.
        let mut cpu_fallback = displayed;
        cpu_fallback.token = 0;
        assert!(!cpu_fallback.matches_show_existing(&pic, (1920, 1080), true, false));
        // Freshly decoded frame (not show_existing) or untracked id 0 must never skip.
        let mut fresh = pic;
        fresh.is_show_existing = false;
        assert!(!displayed.matches_show_existing(&fresh, (1920, 1080), true, false));
        let mut untracked = pic;
        untracked.picture_id = 0;
        assert!(!displayed.matches_show_existing(&untracked, (1920, 1080), true, false));
        // Overwritten slot (new picture_id) or different target/crop/size/export/flip must not skip.
        let mut overwritten = pic;
        overwritten.picture_id = 43;
        assert!(!displayed.matches_show_existing(&overwritten, (1920, 1080), true, false));
        let mut diff_slot = pic;
        diff_slot.target = DisplayTarget::AuxDst(0);
        assert!(!displayed.matches_show_existing(&diff_slot, (1920, 1080), true, false));
        assert!(!displayed.matches_show_existing(&pic, (1280, 720), true, false));
        assert!(!displayed.matches_show_existing(&pic, (1920, 1080), false, false));
        assert!(!displayed.matches_show_existing(&pic, (1920, 1080), true, true));
    }

    #[test]
    fn codec_abi_mapping_and_matrix_tags_match_abi_v7() {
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
