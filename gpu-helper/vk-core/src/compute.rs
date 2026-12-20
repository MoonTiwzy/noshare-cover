//! Compute shader & 1:1 transfer pipeline for Vulkan Video YCbCr (NV12 / P010 /
//! P012 / 4:2:2 / 4:4:4 / Mono) -> 2-plane NV12 (`R8`+`R8G8`) or RGBA8/BGRA8
//! DMA-BUF output, display cropping, chroma siting, scaling, Y-flip, and CPU readback.
//!
//! Free of `noshare-cover`-specific ABI types so the module can be shared
//! verbatim across repositories.

use std::ptr::null;
use std::sync::Arc;

use super::device::{SharedComputeObjects, VkContext};
use super::output::{
    ComputeDstTarget, ComputePostOp, DmaBufAcquireErr, Nv12ScratchViews, OutputHandle, OutputRing,
    OutputShaderPath,
};
use super::session::{DisplayTarget, PendingHandoffCommit, StagingCopyInfo, VideoSession};
use super::shader::{
    ChromaSiting, ColorMatrix, PushParams, YUV_TO_NV12_SPV, YUV_TO_RGB_FORMATLESS_SPV,
    YUV_TO_RGB_RGBA8_SPV, build_nv12_push, build_push, dispatch_groups,
};
use vk_sys as vk;

const FENCE_TIMEOUT_NS: u64 = 5_000_000_000;

/// Geometry and color parameters for converting one decoded picture to output.
#[derive(Clone, Copy, Debug)]
pub struct ConvertRequest {
    pub target: DisplayTarget,
    pub crop_x: u32,
    pub crop_y: u32,
    pub crop_w: u32,
    pub crop_h: u32,
    pub dst_w: u32,
    pub dst_h: u32,
    pub sub_x: u32,
    pub sub_y: u32,
    pub bit_depth: u8,
    pub full_range: bool,
    pub matrix: ColorMatrix,
    pub siting: ChromaSiting,
    pub flip_y: bool,
}

/// Result of [`ComputePipeline::convert_to_output`].
#[derive(Clone, Debug)]
pub struct ConvertOutcome {
    pub handle: OutputHandle,
    /// True if DMA-BUF export remains enabled, but this frame fell back to CPU BGRA8
    /// because all `MAX_OUT` ring buffers are currently held by the compositor.
    pub held_back: bool,
    /// Present if DMA-BUF export failed permanently and was disabled on `OutputRing`.
    pub dmabuf_disabled_reason: Option<String>,
}

/// Pure-CPU eligibility check for zero-compute 1:1 `vkCmdCopyImage` bypass from an 8-bit
/// 4:2:0 decoded picture (`G8_B8R8_2PLANE_420_UNORM`) directly into 2-plane `R8`+`R8G8` NV12.
pub fn can_direct_copy_nv12_params(
    req: &ConvertRequest,
    backed_w: u32,
    backed_h: u32,
    dst_w: u32,
    dst_h: u32,
    src_can_copy: bool,
    dst_can_transfer: bool,
) -> bool {
    src_can_copy
        && dst_can_transfer
        && req.bit_depth == 8
        && req.sub_x == 2
        && req.sub_y == 2
        && !matches!(req.matrix, ColorMatrix::Identity | ColorMatrix::Mono)
        && !req.flip_y
        && req.crop_w == dst_w
        && req.crop_h == dst_h
        && dst_w >= 2
        && dst_h >= 2
        && (dst_w & 1) == 0
        && (dst_h & 1) == 0
        && (req.crop_x & 1) == 0
        && (req.crop_y & 1) == 0
        && req.crop_x.checked_add(dst_w).is_some_and(|e| e <= backed_w)
        && req.crop_y.checked_add(dst_h).is_some_and(|e| e <= backed_h)
}

/// Per-stream compute & transfer execution state referencing device-shared lazily-compiled
/// SPIR-V pipelines, owning only per-stream descriptor sets, command pool/buffer, and fence
/// on `ctx.compute_qf`.
pub struct ComputePipeline {
    ctx: Arc<VkContext>,
    desc_pool: vk::VkDescriptorPool,
    rgb_desc_set: vk::VkDescriptorSet,
    nv12_desc_set: vk::VkDescriptorSet,
    cmd_pool: vk::VkCommandPool,
    cmd_buf: vk::VkCommandBuffer,
    fence: vk::VkFence,
    poisoned: bool,
}

// SAFETY: `ComputePipeline` owns its per-stream Vulkan handles and shares immutable handles
// owned by `ctx`; serialized on the decoder thread.
unsafe impl Send for ComputePipeline {}

impl ComputePipeline {
    /// Construct a lazily initialized per-stream compute & transfer pipeline.
    ///
    /// Allocates zero Vulkan handles up front: `cmd_pool`/`cmd_buf`/`fence` are created on
    /// first `compute_queue` submission, `desc_pool` on first compute-shader dispatch, and
    /// SPIR-V pipelines on first shader variant use. Pure 1:1 `decode_queue` NV12 copy
    /// streams therefore allocate zero compute pools and compile zero shaders.
    pub fn new(ctx: Arc<VkContext>) -> Result<Self, String> {
        Ok(Self {
            ctx,
            desc_pool: vk::VkDescriptorPool::NULL,
            rgb_desc_set: vk::VkDescriptorSet::NULL,
            nv12_desc_set: vk::VkDescriptorSet::NULL,
            cmd_pool: vk::VkCommandPool::NULL,
            cmd_buf: vk::VkCommandBuffer::NULL,
            fence: vk::VkFence::NULL,
            poisoned: false,
        })
    }

    fn ensure_compute_exec(&mut self) -> Result<(), String> {
        if !self.cmd_buf.is_null() && !self.fence.is_null() {
            return Ok(());
        }
        if self.cmd_pool.is_null() {
            let cp_ci = vk::VkCommandPoolCreateInfo {
                flags: vk::VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT
                    | vk::VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
                queue_family_index: self.ctx.compute_qf,
                ..Default::default()
            };
            // SAFETY: `cp_ci` lives on stack and `self.ctx.device` is live.
            let r = unsafe {
                (self.ctx.dev_fn.create_command_pool)(
                    self.ctx.device,
                    &raw const cp_ci,
                    null(),
                    &raw mut self.cmd_pool,
                )
            };
            vk::vk_ok(r)
                .map_err(|e| format!("vkCreateCommandPool (compute): {}", vk::vk_result_name(e)))?;
        }
        if self.cmd_buf.is_null() {
            let cb_ai = vk::VkCommandBufferAllocateInfo {
                command_pool: self.cmd_pool,
                level: vk::VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                command_buffer_count: 1,
                ..Default::default()
            };
            // SAFETY: `self.cmd_pool` is live.
            let r = unsafe {
                (self.ctx.dev_fn.allocate_command_buffers)(
                    self.ctx.device,
                    &raw const cb_ai,
                    &raw mut self.cmd_buf,
                )
            };
            vk::vk_ok(r).map_err(|e| {
                format!(
                    "vkAllocateCommandBuffers (compute): {}",
                    vk::vk_result_name(e)
                )
            })?;
        }
        if self.fence.is_null() {
            let fence_ci = vk::VkFenceCreateInfo::default();
            // SAFETY: `self.ctx.device` is live.
            let r = unsafe {
                (self.ctx.dev_fn.create_fence)(
                    self.ctx.device,
                    &raw const fence_ci,
                    null(),
                    &raw mut self.fence,
                )
            };
            vk::vk_ok(r)
                .map_err(|e| format!("vkCreateFence (compute): {}", vk::vk_result_name(e)))?;
        }
        Ok(())
    }

    fn ensure_desc_pool(&mut self) -> Result<(), String> {
        if !self.desc_pool.is_null() {
            return Ok(());
        }
        // Descriptor pool sized for up to 1 RGB set (2 samplers + 1 storage) and
        // 1 NV12 set (2 samplers + 2 storage), each allocated lazily on first use.
        let pool_sizes = [
            vk::VkDescriptorPoolSize {
                ty: vk::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                descriptor_count: 4,
            },
            vk::VkDescriptorPoolSize {
                ty: vk::VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                descriptor_count: 3,
            },
        ];
        let dp_ci = vk::VkDescriptorPoolCreateInfo {
            max_sets: 2,
            pool_size_count: pool_sizes.len() as u32,
            p_pool_sizes: pool_sizes.as_ptr(),
            ..Default::default()
        };
        // SAFETY: `dp_ci` and `pool_sizes` live on stack.
        let r = unsafe {
            (self.ctx.dev_fn.create_descriptor_pool)(
                self.ctx.device,
                &raw const dp_ci,
                null(),
                &raw mut self.desc_pool,
            )
        };
        vk::vk_ok(r).map_err(|e| format!("vkCreateDescriptorPool: {}", vk::vk_result_name(e)))
    }

    /// True after a compute fence timeout or `VK_ERROR_DEVICE_LOST`. Callers MUST NOT
    /// release or reuse in-flight decode targets (`finish_display`) once poisoned; drop the
    /// pipeline so `vkDeviceWaitIdle` drains GPU work before destroying resources.
    #[inline]
    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    /// Convert a decoded YCbCr picture in `session` into an exported DMA-BUF (2-plane NV12
    /// or 1-plane RGBA8/BGRA8) or CPU BGRA8 frame in `output`, waiting on the compute fence.
    pub fn convert_to_output(
        &mut self,
        session: &mut VideoSession,
        output: &mut OutputRing,
        req: &ConvertRequest,
        next_buffer_id: impl FnOnce() -> u64,
    ) -> Result<ConvertOutcome, String> {
        if self.poisoned {
            return Err("Vulkan compute pipeline poisoned after timeout or device loss".to_owned());
        }

        let dst_w = req.dst_w.max(1);
        let dst_h = req.dst_h.max(1);
        let want_nv12 = req.matrix != ColorMatrix::Identity;
        let backed = session.backed_extent();
        let prefer_direct_copy = want_nv12
            && can_direct_copy_nv12_params(
                req,
                backed.width,
                backed.height,
                dst_w,
                dst_h,
                session.target_can_direct_copy_nv12(req.target),
                true,
            );

        let mut held_back = false;
        let mut dmabuf_disabled_reason: Option<String> = None;
        let mut using_dmabuf = false;

        let dst = if output.export_dmabuf() {
            match output.begin_dmabuf(dst_w, dst_h, want_nv12, prefer_direct_copy, next_buffer_id) {
                Ok(t) => {
                    using_dmabuf = true;
                    t
                }
                Err(DmaBufAcquireErr::RingFull) => {
                    held_back = true;
                    output.begin_bgra(dst_w, dst_h)?
                }
                Err(DmaBufAcquireErr::Fatal(reason)) => {
                    let _ = output.set_export_dmabuf(false);
                    dmabuf_disabled_reason = Some(reason);
                    output.begin_bgra(dst_w, dst_h)?
                }
            }
        } else {
            output.begin_bgra(dst_w, dst_h)?
        };

        let run_res = match dst {
            ComputeDstTarget::Rgb {
                storage_view,
                storage_image,
                shader_path,
                swap_rb,
                post_op,
            } => self.execute_rgb_compute(
                session,
                req,
                dst_w,
                dst_h,
                storage_view,
                storage_image,
                shader_path,
                swap_rb,
                post_op,
            ),
            ComputeDstTarget::Nv12 {
                dmabuf_y,
                dmabuf_uv,
                direct_views,
                can_transfer_dst,
                is_opaque_fd,
            } => {
                let direct_copy = prefer_direct_copy && can_transfer_dst;
                if direct_copy {
                    if session.can_direct_copy_on_decode_queue(req.target) {
                        session.direct_copy_nv12_on_decode_queue(
                            req.target,
                            req.crop_x,
                            req.crop_y,
                            dst_w,
                            dst_h,
                            dmabuf_y,
                            dmabuf_uv,
                            is_opaque_fd,
                        )
                    } else {
                        self.execute_nv12_copy(
                            session,
                            req,
                            dst_w,
                            dst_h,
                            dmabuf_y,
                            dmabuf_uv,
                            is_opaque_fd,
                        )
                    }
                } else if direct_views.is_none() {
                    match output.ensure_nv12_scratch(dst_w, dst_h) {
                        Ok(sc) => self.execute_nv12_compute(
                            session,
                            req,
                            dst_w,
                            dst_h,
                            dmabuf_y,
                            dmabuf_uv,
                            None,
                            Some(sc),
                            is_opaque_fd,
                        ),
                        Err(e) => Err(e),
                    }
                } else {
                    self.execute_nv12_compute(
                        session,
                        req,
                        dst_w,
                        dst_h,
                        dmabuf_y,
                        dmabuf_uv,
                        direct_views,
                        None,
                        is_opaque_fd,
                    )
                }
            }
        };

        if let Err(err) = run_res {
            if self.poisoned || session.is_poisoned() {
                // GPU work may still be in flight; keep `in_flight` alive until Drop calls
                // `vkDeviceWaitIdle` so we never destroy or reuse active GPU resources.
                output.mark_poisoned();
                if self.poisoned {
                    session.mark_poisoned();
                }
            } else {
                session.abort_compute_handoff();
                if using_dmabuf {
                    output.abort_dmabuf();
                }
            }
            return Err(err);
        }

        let handle = if using_dmabuf {
            output.commit_dmabuf()?
        } else {
            output.finish_bgra()?
        };

        Ok(ConvertOutcome {
            handle,
            held_back,
            dmabuf_disabled_reason,
        })
    }

    fn ext_queue_family(&self) -> u32 {
        if self.ctx.ext.queue_family_foreign {
            vk::VK_QUEUE_FAMILY_FOREIGN_EXT
        } else {
            vk::VK_QUEUE_FAMILY_EXTERNAL
        }
    }

    fn ext_release_target(&self, is_opaque_fd: bool) -> (u32, vk::VkImageLayout) {
        if is_opaque_fd {
            // Per Vulkan §11.7.4, OPAQUE_FD within the same driver uses VK_QUEUE_FAMILY_EXTERNAL
            // and SHADER_READ_ONLY_OPTIMAL (valid on `compute_qf` which has COMPUTE_BIT).
            (
                vk::VK_QUEUE_FAMILY_EXTERNAL,
                vk::VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            )
        } else {
            (self.ext_queue_family(), vk::VK_IMAGE_LAYOUT_GENERAL)
        }
    }

    fn begin_compute_cmd(&mut self) -> Result<(), String> {
        self.ensure_compute_exec()?;
        // SAFETY: previous compute submission waited on `self.fence`, so `self.cmd_buf` is idle.
        let r = unsafe { (self.ctx.dev_fn.reset_command_buffer)(self.cmd_buf, 0) };
        vk::vk_ok(r)
            .map_err(|e| format!("vkResetCommandBuffer (compute): {}", vk::vk_result_name(e)))?;
        let bi = vk::VkCommandBufferBeginInfo {
            flags: vk::VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            ..Default::default()
        };
        // SAFETY: `self.cmd_buf` was just reset.
        let r = unsafe { (self.ctx.dev_fn.begin_command_buffer)(self.cmd_buf, &raw const bi) };
        vk::vk_ok(r)
            .map_err(|e| format!("vkBeginCommandBuffer (compute): {}", vk::vk_result_name(e)))
    }

    fn submit_and_wait(
        &mut self,
        session: &mut VideoSession,
        pending_commit: PendingHandoffCommit,
        wait_semaphore: Option<vk::VkSemaphore>,
        wait_stage_mask: vk::VkFlags64,
    ) -> Result<(), String> {
        // SAFETY: `self.cmd_buf` is in recording state.
        let r = unsafe { (self.ctx.dev_fn.end_command_buffer)(self.cmd_buf) };
        vk::vk_ok(r)
            .map_err(|e| format!("vkEndCommandBuffer (compute): {}", vk::vk_result_name(e)))?;

        // SAFETY: `self.fence` is idle.
        let r =
            unsafe { (self.ctx.dev_fn.reset_fences)(self.ctx.device, 1, &raw const self.fence) };
        vk::vk_ok(r).map_err(|e| format!("vkResetFences (compute): {}", vk::vk_result_name(e)))?;

        let wait_info = wait_semaphore.map(|sem| vk::VkSemaphoreSubmitInfo {
            semaphore: sem,
            stage_mask: wait_stage_mask,
            ..Default::default()
        });
        let cb_info = vk::VkCommandBufferSubmitInfo {
            command_buffer: self.cmd_buf,
            ..Default::default()
        };
        let submit = vk::VkSubmitInfo2 {
            wait_semaphore_info_count: u32::from(wait_info.is_some()),
            p_wait_semaphore_infos: wait_info.as_ref().map_or(null(), |w| &raw const *w),
            command_buffer_info_count: 1,
            p_command_buffer_infos: &raw const cb_info,
            ..Default::default()
        };
        // SAFETY: `self.cmd_buf` is executable on `compute_qf`, `self.fence` is unsignaled,
        // and `wait_info` (if present) points to a live stack struct referencing `handoff_sem`.
        let r = unsafe { self.ctx.submit_compute_queue(&submit, self.fence) };
        if let Err(e) = vk::vk_ok(r) {
            if e == vk::VK_ERROR_DEVICE_LOST {
                self.poisoned = true;
            }
            return Err(format!(
                "vkQueueSubmit2 (compute): {}",
                vk::vk_result_name(e)
            ));
        }

        // Only advance `dpb_states`/`aux_dsts` state AFTER compute queue submission succeeded
        // (and mark `handoff_sem` consumed by `compute_queue`).
        session.commit_compute_handoff(pending_commit);

        // SAFETY: `self.fence` was just submitted on `compute_queue`.
        let r = unsafe {
            (self.ctx.dev_fn.wait_for_fences)(
                self.ctx.device,
                1,
                &raw const self.fence,
                vk::VK_TRUE,
                FENCE_TIMEOUT_NS,
            )
        };
        if let Err(e) = vk::vk_ok(r) {
            self.poisoned = true;
            return Err(format!(
                "vkWaitForFences (compute): {}",
                vk::vk_result_name(e)
            ));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_nv12_copy(
        &mut self,
        session: &mut VideoSession,
        req: &ConvertRequest,
        dst_w: u32,
        dst_h: u32,
        dmabuf_y: vk::VkImage,
        dmabuf_uv: vk::VkImage,
        is_opaque_fd: bool,
    ) -> Result<(), String> {
        let read = session.prepare_for_compute(req.target, true)?;
        self.begin_compute_cmd()?;

        // Pre-copy barriers: source acquire + Y/UV DMA-BUF dst -> TRANSFER_DST_OPTIMAL.
        let mut pre_bars = [vk::VkImageMemoryBarrier2::default(); 3];
        let mut pre_n = 0usize;
        if let Some(acq) = read.acquire_barrier {
            pre_bars[pre_n] = acq;
            pre_n += 1;
        }
        pre_bars[pre_n] = simple_image_barrier(
            dmabuf_y,
            vk::VK_PIPELINE_STAGE_2_NONE,
            vk::VK_ACCESS_2_NONE,
            vk::VK_PIPELINE_STAGE_2_COPY_BIT,
            vk::VK_ACCESS_2_TRANSFER_WRITE_BIT,
            vk::VK_IMAGE_LAYOUT_UNDEFINED,
            vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            vk::VK_QUEUE_FAMILY_IGNORED,
            vk::VK_QUEUE_FAMILY_IGNORED,
        );
        pre_n += 1;
        pre_bars[pre_n] = simple_image_barrier(
            dmabuf_uv,
            vk::VK_PIPELINE_STAGE_2_NONE,
            vk::VK_ACCESS_2_NONE,
            vk::VK_PIPELINE_STAGE_2_COPY_BIT,
            vk::VK_ACCESS_2_TRANSFER_WRITE_BIT,
            vk::VK_IMAGE_LAYOUT_UNDEFINED,
            vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            vk::VK_QUEUE_FAMILY_IGNORED,
            vk::VK_QUEUE_FAMILY_IGNORED,
        );
        pre_n += 1;
        emit_image_barriers(&self.ctx, self.cmd_buf, &pre_bars[..pre_n]);
        if let Some(extra) = read.extra_barrier {
            emit_image_barriers(&self.ctx, self.cmd_buf, &[extra]);
        }

        // Plane 0 (luma) -> R8_UNORM DMA-BUF, Plane 1 (chroma) -> R8G8_UNORM DMA-BUF.
        let y_region = vk::VkImageCopy {
            src_subresource: vk::VkImageSubresourceLayers {
                aspect_mask: vk::VK_IMAGE_ASPECT_PLANE_0_BIT,
                mip_level: 0,
                base_array_layer: read.src_layer,
                layer_count: 1,
            },
            src_offset: vk::VkOffset3D {
                x: req.crop_x as i32,
                y: req.crop_y as i32,
                z: 0,
            },
            dst_subresource: vk::VkImageSubresourceLayers {
                aspect_mask: vk::VK_IMAGE_ASPECT_COLOR_BIT,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            dst_offset: vk::VkOffset3D { x: 0, y: 0, z: 0 },
            extent: vk::VkExtent3D {
                width: dst_w,
                height: dst_h,
                depth: 1,
            },
        };
        let uv_region = vk::VkImageCopy {
            src_subresource: vk::VkImageSubresourceLayers {
                aspect_mask: vk::VK_IMAGE_ASPECT_PLANE_1_BIT,
                mip_level: 0,
                base_array_layer: read.src_layer,
                layer_count: 1,
            },
            src_offset: vk::VkOffset3D {
                x: (req.crop_x / 2) as i32,
                y: (req.crop_y / 2) as i32,
                z: 0,
            },
            dst_subresource: vk::VkImageSubresourceLayers {
                aspect_mask: vk::VK_IMAGE_ASPECT_COLOR_BIT,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            dst_offset: vk::VkOffset3D { x: 0, y: 0, z: 0 },
            extent: vk::VkExtent3D {
                width: dst_w / 2,
                height: dst_h / 2,
                depth: 1,
            },
        };
        // SAFETY: `read.src_image` is `G8_B8R8_2PLANE_420_UNORM` in `TRANSFER_SRC_OPTIMAL`
        // with `TRANSFER_SRC_BIT`; `dmabuf_y` (`R8_UNORM`) and `dmabuf_uv` (`R8G8_UNORM`) are
        // in `TRANSFER_DST_OPTIMAL` with exact plane-compatible formats and verified bounds.
        unsafe {
            (self.ctx.dev_fn.cmd_copy_image)(
                self.cmd_buf,
                read.src_image,
                vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                dmabuf_y,
                vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1,
                &raw const y_region,
            );
            (self.ctx.dev_fn.cmd_copy_image)(
                self.cmd_buf,
                read.src_image,
                vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                dmabuf_uv,
                vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1,
                &raw const uv_region,
            );
        }

        // Release both NV12 planes to EXTERNAL (OPAQUE_FD) or FOREIGN_EXT/EXTERNAL (DMA-BUF)
        // + optional COINCIDE DPB return.
        let (ext_qf, ext_layout) = self.ext_release_target(is_opaque_fd);
        let mut post_bars = [vk::VkImageMemoryBarrier2::default(); 3];
        let mut post_n = 0usize;
        post_bars[post_n] = simple_image_barrier(
            dmabuf_y,
            vk::VK_PIPELINE_STAGE_2_COPY_BIT,
            vk::VK_ACCESS_2_TRANSFER_WRITE_BIT,
            vk::VK_PIPELINE_STAGE_2_NONE,
            vk::VK_ACCESS_2_NONE,
            vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            ext_layout,
            self.ctx.compute_qf,
            ext_qf,
        );
        post_n += 1;
        post_bars[post_n] = simple_image_barrier(
            dmabuf_uv,
            vk::VK_PIPELINE_STAGE_2_COPY_BIT,
            vk::VK_ACCESS_2_TRANSFER_WRITE_BIT,
            vk::VK_PIPELINE_STAGE_2_NONE,
            vk::VK_ACCESS_2_NONE,
            vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            ext_layout,
            self.ctx.compute_qf,
            ext_qf,
        );
        post_n += 1;
        if let Some(rel) = read.release_barrier {
            post_bars[post_n] = rel;
            post_n += 1;
        }
        emit_image_barriers(&self.ctx, self.cmd_buf, &post_bars[..post_n]);

        self.submit_and_wait(
            session,
            read.pending_commit,
            read.wait_semaphore,
            vk::VK_PIPELINE_STAGE_2_COPY_BIT,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_nv12_compute(
        &mut self,
        session: &mut VideoSession,
        req: &ConvertRequest,
        dst_w: u32,
        dst_h: u32,
        dmabuf_y: vk::VkImage,
        dmabuf_uv: vk::VkImage,
        direct_views: Option<(vk::VkImageView, vk::VkImageView)>,
        scratch: Option<Nv12ScratchViews>,
        is_opaque_fd: bool,
    ) -> Result<(), String> {
        let (dst_y_img, dst_y_view, dst_uv_img, dst_uv_view, tier2_copy) =
            if let Some((yv, uvv)) = direct_views {
                (dmabuf_y, yv, dmabuf_uv, uvv, false)
            } else if let Some(sc) = scratch {
                (sc.y_image, sc.y_view, sc.uv_image, sc.uv_view, true)
            } else {
                return Err("NV12 compute target missing storage views".to_owned());
            };

        let (set_layout, pipe_layout, pipeline) =
            self.ctx.with_shared_compute(ensure_nv12_pipeline)?;
        if self.nv12_desc_set.is_null() {
            self.nv12_desc_set = self.allocate_desc_set(set_layout)?;
        }

        let backed = session.backed_extent();
        let read = session.prepare_for_compute(req.target, false)?;

        let img_infos = [
            vk::VkDescriptorImageInfo {
                sampler: vk::VkSampler::NULL,
                image_view: read.y_view,
                image_layout: vk::VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            },
            vk::VkDescriptorImageInfo {
                sampler: vk::VkSampler::NULL,
                image_view: read.uv_view,
                image_layout: vk::VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            },
            vk::VkDescriptorImageInfo {
                sampler: vk::VkSampler::NULL,
                image_view: dst_y_view,
                image_layout: vk::VK_IMAGE_LAYOUT_GENERAL,
            },
            vk::VkDescriptorImageInfo {
                sampler: vk::VkSampler::NULL,
                image_view: dst_uv_view,
                image_layout: vk::VK_IMAGE_LAYOUT_GENERAL,
            },
        ];
        let writes = [
            vk::VkWriteDescriptorSet {
                dst_set: self.nv12_desc_set,
                dst_binding: 0,
                descriptor_count: 1,
                descriptor_type: vk::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                p_image_info: &raw const img_infos[0],
                ..Default::default()
            },
            vk::VkWriteDescriptorSet {
                dst_set: self.nv12_desc_set,
                dst_binding: 1,
                descriptor_count: 1,
                descriptor_type: vk::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                p_image_info: &raw const img_infos[1],
                ..Default::default()
            },
            vk::VkWriteDescriptorSet {
                dst_set: self.nv12_desc_set,
                dst_binding: 2,
                descriptor_count: 1,
                descriptor_type: vk::VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                p_image_info: &raw const img_infos[2],
                ..Default::default()
            },
            vk::VkWriteDescriptorSet {
                dst_set: self.nv12_desc_set,
                dst_binding: 3,
                descriptor_count: 1,
                descriptor_type: vk::VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                p_image_info: &raw const img_infos[3],
                ..Default::default()
            },
        ];
        // SAFETY: `self.nv12_desc_set` is idle; `writes` and `img_infos` live on stack.
        unsafe {
            (self.ctx.dev_fn.update_descriptor_sets)(
                self.ctx.device,
                writes.len() as u32,
                writes.as_ptr(),
                0,
                null(),
            );
        }

        let push = build_nv12_push(&PushParams {
            coded_w: backed.width,
            coded_h: backed.height,
            crop_x: req.crop_x,
            crop_y: req.crop_y,
            crop_w: req.crop_w,
            crop_h: req.crop_h,
            dst_w,
            dst_h,
            sub_x: req.sub_x,
            sub_y: req.sub_y,
            bit_depth: req.bit_depth,
            full_range: req.full_range,
            matrix: req.matrix,
            siting: req.siting,
            flip_y: req.flip_y,
            swap_rb: false,
        });
        let push_bytes = push.to_bytes();

        self.begin_compute_cmd()?;

        let mut pre_bars = [vk::VkImageMemoryBarrier2::default(); 4];
        let mut pre_n = 0usize;
        if let Some(acq) = read.acquire_barrier {
            pre_bars[pre_n] = acq;
            pre_n += 1;
        }
        if let Some(sc) = read.staging_copy {
            pre_bars[pre_n] = simple_image_barrier(
                sc.dst_image,
                vk::VK_PIPELINE_STAGE_2_NONE,
                vk::VK_ACCESS_2_NONE,
                vk::VK_PIPELINE_STAGE_2_COPY_BIT,
                vk::VK_ACCESS_2_TRANSFER_WRITE_BIT,
                vk::VK_IMAGE_LAYOUT_UNDEFINED,
                vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                vk::VK_QUEUE_FAMILY_IGNORED,
                vk::VK_QUEUE_FAMILY_IGNORED,
            );
            pre_n += 1;
        }
        pre_bars[pre_n] = simple_image_barrier(
            dst_y_img,
            vk::VK_PIPELINE_STAGE_2_NONE,
            vk::VK_ACCESS_2_NONE,
            vk::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            vk::VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            vk::VK_IMAGE_LAYOUT_UNDEFINED,
            vk::VK_IMAGE_LAYOUT_GENERAL,
            vk::VK_QUEUE_FAMILY_IGNORED,
            vk::VK_QUEUE_FAMILY_IGNORED,
        );
        pre_n += 1;
        pre_bars[pre_n] = simple_image_barrier(
            dst_uv_img,
            vk::VK_PIPELINE_STAGE_2_NONE,
            vk::VK_ACCESS_2_NONE,
            vk::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            vk::VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            vk::VK_IMAGE_LAYOUT_UNDEFINED,
            vk::VK_IMAGE_LAYOUT_GENERAL,
            vk::VK_QUEUE_FAMILY_IGNORED,
            vk::VK_QUEUE_FAMILY_IGNORED,
        );
        pre_n += 1;
        emit_image_barriers(&self.ctx, self.cmd_buf, &pre_bars[..pre_n]);
        if let Some(extra) = read.extra_barrier {
            emit_image_barriers(&self.ctx, self.cmd_buf, &[extra]);
        }

        if let Some(sc) = read.staging_copy {
            self.record_fallback_staging_copy(sc);
        }

        let (gx, gy) = dispatch_groups(dst_w, dst_h);
        // SAFETY: `self.cmd_buf` is recording; pipeline, layout, descriptor set, and push bytes are valid.
        unsafe {
            (self.ctx.dev_fn.cmd_bind_pipeline)(
                self.cmd_buf,
                vk::VK_PIPELINE_BIND_POINT_COMPUTE,
                pipeline,
            );
            (self.ctx.dev_fn.cmd_bind_descriptor_sets)(
                self.cmd_buf,
                vk::VK_PIPELINE_BIND_POINT_COMPUTE,
                pipe_layout,
                0,
                1,
                &raw const self.nv12_desc_set,
                0,
                null(),
            );
            (self.ctx.dev_fn.cmd_push_constants)(
                self.cmd_buf,
                pipe_layout,
                vk::VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                push_bytes.len() as u32,
                push_bytes.as_ptr().cast(),
            );
            (self.ctx.dev_fn.cmd_dispatch)(self.cmd_buf, gx, gy, 1);
        }

        let (ext_qf, ext_layout) = self.ext_release_target(is_opaque_fd);
        if !tier2_copy {
            let mut post_bars = [vk::VkImageMemoryBarrier2::default(); 3];
            let mut n = 0usize;
            post_bars[n] = simple_image_barrier(
                dmabuf_y,
                vk::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                vk::VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                vk::VK_PIPELINE_STAGE_2_NONE,
                vk::VK_ACCESS_2_NONE,
                vk::VK_IMAGE_LAYOUT_GENERAL,
                ext_layout,
                self.ctx.compute_qf,
                ext_qf,
            );
            n += 1;
            post_bars[n] = simple_image_barrier(
                dmabuf_uv,
                vk::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                vk::VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                vk::VK_PIPELINE_STAGE_2_NONE,
                vk::VK_ACCESS_2_NONE,
                vk::VK_IMAGE_LAYOUT_GENERAL,
                ext_layout,
                self.ctx.compute_qf,
                ext_qf,
            );
            n += 1;
            if let Some(rel) = read.release_barrier {
                post_bars[n] = rel;
                n += 1;
            }
            emit_image_barriers(&self.ctx, self.cmd_buf, &post_bars[..n]);
        } else {
            let mut bars = [vk::VkImageMemoryBarrier2::default(); 5];
            let mut n = 0usize;
            bars[n] = simple_image_barrier(
                dst_y_img,
                vk::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                vk::VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                vk::VK_PIPELINE_STAGE_2_COPY_BIT,
                vk::VK_ACCESS_2_TRANSFER_READ_BIT,
                vk::VK_IMAGE_LAYOUT_GENERAL,
                vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                vk::VK_QUEUE_FAMILY_IGNORED,
                vk::VK_QUEUE_FAMILY_IGNORED,
            );
            n += 1;
            bars[n] = simple_image_barrier(
                dst_uv_img,
                vk::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                vk::VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                vk::VK_PIPELINE_STAGE_2_COPY_BIT,
                vk::VK_ACCESS_2_TRANSFER_READ_BIT,
                vk::VK_IMAGE_LAYOUT_GENERAL,
                vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                vk::VK_QUEUE_FAMILY_IGNORED,
                vk::VK_QUEUE_FAMILY_IGNORED,
            );
            n += 1;
            bars[n] = simple_image_barrier(
                dmabuf_y,
                vk::VK_PIPELINE_STAGE_2_NONE,
                vk::VK_ACCESS_2_NONE,
                vk::VK_PIPELINE_STAGE_2_COPY_BIT,
                vk::VK_ACCESS_2_TRANSFER_WRITE_BIT,
                vk::VK_IMAGE_LAYOUT_UNDEFINED,
                vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                vk::VK_QUEUE_FAMILY_IGNORED,
                vk::VK_QUEUE_FAMILY_IGNORED,
            );
            n += 1;
            bars[n] = simple_image_barrier(
                dmabuf_uv,
                vk::VK_PIPELINE_STAGE_2_NONE,
                vk::VK_ACCESS_2_NONE,
                vk::VK_PIPELINE_STAGE_2_COPY_BIT,
                vk::VK_ACCESS_2_TRANSFER_WRITE_BIT,
                vk::VK_IMAGE_LAYOUT_UNDEFINED,
                vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                vk::VK_QUEUE_FAMILY_IGNORED,
                vk::VK_QUEUE_FAMILY_IGNORED,
            );
            n += 1;
            if let Some(rel) = read.release_barrier {
                bars[n] = rel;
                n += 1;
            }
            emit_image_barriers(&self.ctx, self.cmd_buf, &bars[..n]);

            let y_reg = plane_copy_region(vk::VK_IMAGE_ASPECT_COLOR_BIT, 0, dst_w, dst_h);
            let uv_reg = plane_copy_region(
                vk::VK_IMAGE_ASPECT_COLOR_BIT,
                0,
                dst_w.div_ceil(2),
                dst_h.div_ceil(2),
            );
            // SAFETY: matching single-plane `R8_UNORM` and `R8G8_UNORM` images in transfer layouts.
            unsafe {
                (self.ctx.dev_fn.cmd_copy_image)(
                    self.cmd_buf,
                    dst_y_img,
                    vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    dmabuf_y,
                    vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    1,
                    &raw const y_reg,
                );
                (self.ctx.dev_fn.cmd_copy_image)(
                    self.cmd_buf,
                    dst_uv_img,
                    vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    dmabuf_uv,
                    vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    1,
                    &raw const uv_reg,
                );
            }

            let ext_rels = [
                simple_image_barrier(
                    dmabuf_y,
                    vk::VK_PIPELINE_STAGE_2_COPY_BIT,
                    vk::VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    vk::VK_PIPELINE_STAGE_2_NONE,
                    vk::VK_ACCESS_2_NONE,
                    vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    ext_layout,
                    self.ctx.compute_qf,
                    ext_qf,
                ),
                simple_image_barrier(
                    dmabuf_uv,
                    vk::VK_PIPELINE_STAGE_2_COPY_BIT,
                    vk::VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    vk::VK_PIPELINE_STAGE_2_NONE,
                    vk::VK_ACCESS_2_NONE,
                    vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    ext_layout,
                    self.ctx.compute_qf,
                    ext_qf,
                ),
            ];
            emit_image_barriers(&self.ctx, self.cmd_buf, &ext_rels);
        }

        self.submit_and_wait(
            session,
            read.pending_commit,
            read.wait_semaphore,
            vk::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | vk::VK_PIPELINE_STAGE_2_COPY_BIT,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_rgb_compute(
        &mut self,
        session: &mut VideoSession,
        req: &ConvertRequest,
        dst_w: u32,
        dst_h: u32,
        storage_view: vk::VkImageView,
        storage_image: vk::VkImage,
        shader_path: OutputShaderPath,
        swap_rb: bool,
        post_op: ComputePostOp,
    ) -> Result<(), String> {
        let (set_layout, pipe_layout, pipeline) = self
            .ctx
            .with_shared_compute(|ctx, objs| ensure_rgb_pipeline(ctx, objs, shader_path))?;
        if self.rgb_desc_set.is_null() {
            self.rgb_desc_set = self.allocate_desc_set(set_layout)?;
        }

        let backed = session.backed_extent();
        let read = session.prepare_for_compute(req.target, false)?;

        // Update descriptor set bindings 0 (Y), 1 (UV), 2 (DST storage image).
        let img_infos = [
            vk::VkDescriptorImageInfo {
                sampler: vk::VkSampler::NULL, // immutable sampler bound in layout
                image_view: read.y_view,
                image_layout: vk::VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            },
            vk::VkDescriptorImageInfo {
                sampler: vk::VkSampler::NULL,
                image_view: read.uv_view,
                image_layout: vk::VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            },
            vk::VkDescriptorImageInfo {
                sampler: vk::VkSampler::NULL,
                image_view: storage_view,
                image_layout: vk::VK_IMAGE_LAYOUT_GENERAL,
            },
        ];
        let writes = [
            vk::VkWriteDescriptorSet {
                dst_set: self.rgb_desc_set,
                dst_binding: 0,
                descriptor_count: 1,
                descriptor_type: vk::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                p_image_info: &raw const img_infos[0],
                ..Default::default()
            },
            vk::VkWriteDescriptorSet {
                dst_set: self.rgb_desc_set,
                dst_binding: 1,
                descriptor_count: 1,
                descriptor_type: vk::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                p_image_info: &raw const img_infos[1],
                ..Default::default()
            },
            vk::VkWriteDescriptorSet {
                dst_set: self.rgb_desc_set,
                dst_binding: 2,
                descriptor_count: 1,
                descriptor_type: vk::VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                p_image_info: &raw const img_infos[2],
                ..Default::default()
            },
        ];
        // SAFETY: `self.rgb_desc_set` is idle; `writes` and `img_infos` live on stack.
        unsafe {
            (self.ctx.dev_fn.update_descriptor_sets)(
                self.ctx.device,
                writes.len() as u32,
                writes.as_ptr(),
                0,
                null(),
            );
        }

        let push = build_push(&PushParams {
            coded_w: backed.width,
            coded_h: backed.height,
            crop_x: req.crop_x,
            crop_y: req.crop_y,
            crop_w: req.crop_w,
            crop_h: req.crop_h,
            dst_w,
            dst_h,
            sub_x: req.sub_x,
            sub_y: req.sub_y,
            bit_depth: req.bit_depth,
            full_range: req.full_range,
            matrix: req.matrix,
            siting: req.siting,
            flip_y: req.flip_y,
            swap_rb,
        });
        let push_bytes = push.to_bytes();

        self.begin_compute_cmd()?;

        // Pre-dispatch barriers: optional source acquire + optional fallback copy dst + storage dst.
        let mut pre_bars = [vk::VkImageMemoryBarrier2::default(); 3];
        let mut pre_n = 0usize;
        if let Some(acq) = read.acquire_barrier {
            pre_bars[pre_n] = acq;
            pre_n += 1;
        }
        if let Some(sc) = read.staging_copy {
            pre_bars[pre_n] = simple_image_barrier(
                sc.dst_image,
                vk::VK_PIPELINE_STAGE_2_NONE,
                vk::VK_ACCESS_2_NONE,
                vk::VK_PIPELINE_STAGE_2_COPY_BIT,
                vk::VK_ACCESS_2_TRANSFER_WRITE_BIT,
                vk::VK_IMAGE_LAYOUT_UNDEFINED,
                vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                vk::VK_QUEUE_FAMILY_IGNORED,
                vk::VK_QUEUE_FAMILY_IGNORED,
            );
            pre_n += 1;
        }
        pre_bars[pre_n] = simple_image_barrier(
            storage_image,
            vk::VK_PIPELINE_STAGE_2_NONE,
            vk::VK_ACCESS_2_NONE,
            vk::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            vk::VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            vk::VK_IMAGE_LAYOUT_UNDEFINED,
            vk::VK_IMAGE_LAYOUT_GENERAL,
            vk::VK_QUEUE_FAMILY_IGNORED,
            vk::VK_QUEUE_FAMILY_IGNORED,
        );
        pre_n += 1;
        emit_image_barriers(&self.ctx, self.cmd_buf, &pre_bars[..pre_n]);
        if let Some(extra) = read.extra_barrier {
            emit_image_barriers(&self.ctx, self.cmd_buf, &[extra]);
        }

        if let Some(sc) = read.staging_copy {
            self.record_fallback_staging_copy(sc);
        }

        // Dispatch YCbCr -> RGB compute shader.
        let (gx, gy) = dispatch_groups(dst_w, dst_h);
        // SAFETY: `self.cmd_buf` is recording; pipeline, layout, descriptor set, and push bytes are valid.
        unsafe {
            (self.ctx.dev_fn.cmd_bind_pipeline)(
                self.cmd_buf,
                vk::VK_PIPELINE_BIND_POINT_COMPUTE,
                pipeline,
            );
            (self.ctx.dev_fn.cmd_bind_descriptor_sets)(
                self.cmd_buf,
                vk::VK_PIPELINE_BIND_POINT_COMPUTE,
                pipe_layout,
                0,
                1,
                &raw const self.rgb_desc_set,
                0,
                null(),
            );
            (self.ctx.dev_fn.cmd_push_constants)(
                self.cmd_buf,
                pipe_layout,
                vk::VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                push_bytes.len() as u32,
                push_bytes.as_ptr().cast(),
            );
            (self.ctx.dev_fn.cmd_dispatch)(self.cmd_buf, gx, gy, 1);
        }

        // Post-dispatch barriers / copies + optional COINCIDE DPB return-release.
        let ext_qf = self.ext_queue_family();
        match post_op {
            ComputePostOp::DmaBufDirectRelease => {
                let mut bars = [vk::VkImageMemoryBarrier2::default(); 2];
                let mut n = 0usize;
                bars[n] = simple_image_barrier(
                    storage_image,
                    vk::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    vk::VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    vk::VK_PIPELINE_STAGE_2_NONE,
                    vk::VK_ACCESS_2_NONE,
                    vk::VK_IMAGE_LAYOUT_GENERAL,
                    vk::VK_IMAGE_LAYOUT_GENERAL,
                    self.ctx.compute_qf,
                    ext_qf,
                );
                n += 1;
                if let Some(rel) = read.release_barrier {
                    bars[n] = rel;
                    n += 1;
                }
                emit_image_barriers(&self.ctx, self.cmd_buf, &bars[..n]);
            }
            ComputePostOp::DmaBufCopyAndRelease { dmabuf_image } => {
                let mut bars = [vk::VkImageMemoryBarrier2::default(); 3];
                let mut n = 0usize;
                bars[n] = simple_image_barrier(
                    storage_image,
                    vk::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    vk::VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    vk::VK_PIPELINE_STAGE_2_COPY_BIT,
                    vk::VK_ACCESS_2_TRANSFER_READ_BIT,
                    vk::VK_IMAGE_LAYOUT_GENERAL,
                    vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    vk::VK_QUEUE_FAMILY_IGNORED,
                    vk::VK_QUEUE_FAMILY_IGNORED,
                );
                n += 1;
                bars[n] = simple_image_barrier(
                    dmabuf_image,
                    vk::VK_PIPELINE_STAGE_2_NONE,
                    vk::VK_ACCESS_2_NONE,
                    vk::VK_PIPELINE_STAGE_2_COPY_BIT,
                    vk::VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    vk::VK_IMAGE_LAYOUT_UNDEFINED,
                    vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    vk::VK_QUEUE_FAMILY_IGNORED,
                    vk::VK_QUEUE_FAMILY_IGNORED,
                );
                n += 1;
                if let Some(rel) = read.release_barrier {
                    bars[n] = rel;
                    n += 1;
                }
                emit_image_barriers(&self.ctx, self.cmd_buf, &bars[..n]);

                let region = plane_copy_region(vk::VK_IMAGE_ASPECT_COLOR_BIT, 0, dst_w, dst_h);
                // SAFETY: both images are 32bpp size-compatible and in TRANSFER_SRC / TRANSFER_DST layouts.
                unsafe {
                    (self.ctx.dev_fn.cmd_copy_image)(
                        self.cmd_buf,
                        storage_image,
                        vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        dmabuf_image,
                        vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        1,
                        &raw const region,
                    );
                }

                let ext_rel = simple_image_barrier(
                    dmabuf_image,
                    vk::VK_PIPELINE_STAGE_2_COPY_BIT,
                    vk::VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    vk::VK_PIPELINE_STAGE_2_NONE,
                    vk::VK_ACCESS_2_NONE,
                    vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    vk::VK_IMAGE_LAYOUT_GENERAL,
                    self.ctx.compute_qf,
                    ext_qf,
                );
                emit_image_barriers(&self.ctx, self.cmd_buf, &[ext_rel]);
            }
            ComputePostOp::CpuReadbackCopy { host_buffer } => {
                let mut bars = [vk::VkImageMemoryBarrier2::default(); 2];
                let mut n = 0usize;
                bars[n] = simple_image_barrier(
                    storage_image,
                    vk::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    vk::VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    vk::VK_PIPELINE_STAGE_2_COPY_BIT,
                    vk::VK_ACCESS_2_TRANSFER_READ_BIT,
                    vk::VK_IMAGE_LAYOUT_GENERAL,
                    vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    vk::VK_QUEUE_FAMILY_IGNORED,
                    vk::VK_QUEUE_FAMILY_IGNORED,
                );
                n += 1;
                if let Some(rel) = read.release_barrier {
                    bars[n] = rel;
                    n += 1;
                }
                emit_image_barriers(&self.ctx, self.cmd_buf, &bars[..n]);

                let copy_region = vk::VkBufferImageCopy {
                    buffer_offset: 0,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::VkImageSubresourceLayers {
                        aspect_mask: vk::VK_IMAGE_ASPECT_COLOR_BIT,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    image_offset: vk::VkOffset3D { x: 0, y: 0, z: 0 },
                    image_extent: vk::VkExtent3D {
                        width: dst_w,
                        height: dst_h,
                        depth: 1,
                    },
                };
                // SAFETY: `storage_image` is in `TRANSFER_SRC_OPTIMAL` and `host_buffer` fits `dst_w * dst_h * 4`.
                unsafe {
                    (self.ctx.dev_fn.cmd_copy_image_to_buffer)(
                        self.cmd_buf,
                        storage_image,
                        vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        host_buffer,
                        1,
                        &raw const copy_region,
                    );
                }

                let buf_bar = vk::VkBufferMemoryBarrier2 {
                    src_stage_mask: vk::VK_PIPELINE_STAGE_2_COPY_BIT,
                    src_access_mask: vk::VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    dst_stage_mask: vk::VK_PIPELINE_STAGE_2_HOST_BIT,
                    dst_access_mask: vk::VK_ACCESS_2_HOST_READ_BIT,
                    src_queue_family_index: vk::VK_QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: vk::VK_QUEUE_FAMILY_IGNORED,
                    buffer: host_buffer,
                    offset: 0,
                    size: vk::VK_WHOLE_SIZE,
                    ..Default::default()
                };
                let dep = vk::VkDependencyInfo {
                    buffer_memory_barrier_count: 1,
                    p_buffer_memory_barriers: &raw const buf_bar,
                    ..Default::default()
                };
                // SAFETY: `self.cmd_buf` is recording and `buf_bar` lives on stack.
                unsafe { (self.ctx.dev_fn.cmd_pipeline_barrier2)(self.cmd_buf, &raw const dep) };
            }
        }

        self.submit_and_wait(
            session,
            read.pending_commit,
            read.wait_semaphore,
            vk::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | vk::VK_PIPELINE_STAGE_2_COPY_BIT,
        )
    }

    fn record_fallback_staging_copy(&self, sc: StagingCopyInfo) {
        let mut regions = [vk::VkImageCopy::default(); 2];
        let reg_n = if sc.is_single_plane {
            regions[0] = plane_copy_region(
                vk::VK_IMAGE_ASPECT_COLOR_BIT,
                sc.src_layer,
                sc.extent.width,
                sc.extent.height,
            );
            1
        } else {
            regions[0] = plane_copy_region(
                vk::VK_IMAGE_ASPECT_PLANE_0_BIT,
                sc.src_layer,
                sc.extent.width,
                sc.extent.height,
            );
            regions[1] = plane_copy_region(
                vk::VK_IMAGE_ASPECT_PLANE_1_BIT,
                sc.src_layer,
                sc.extent.width.div_ceil(sc.sub_x.max(1)),
                sc.extent.height.div_ceil(sc.sub_y.max(1)),
            );
            2
        };
        // SAFETY: both images are in TRANSFER_SRC / TRANSFER_DST layouts with matching formats.
        unsafe {
            (self.ctx.dev_fn.cmd_copy_image)(
                self.cmd_buf,
                sc.src_image,
                vk::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                sc.dst_image,
                vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                reg_n,
                regions.as_ptr(),
            );
        }
        let ready_bar = simple_image_barrier(
            sc.dst_image,
            vk::VK_PIPELINE_STAGE_2_COPY_BIT,
            vk::VK_ACCESS_2_TRANSFER_WRITE_BIT,
            vk::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            vk::VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            vk::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            vk::VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            vk::VK_QUEUE_FAMILY_IGNORED,
            vk::VK_QUEUE_FAMILY_IGNORED,
        );
        emit_image_barriers(&self.ctx, self.cmd_buf, &[ready_bar]);
    }

    fn allocate_desc_set(
        &mut self,
        set_layout: vk::VkDescriptorSetLayout,
    ) -> Result<vk::VkDescriptorSet, String> {
        self.ensure_desc_pool()?;
        let ds_ai = vk::VkDescriptorSetAllocateInfo {
            descriptor_pool: self.desc_pool,
            descriptor_set_count: 1,
            p_set_layouts: &raw const set_layout,
            ..Default::default()
        };
        let mut set = vk::VkDescriptorSet::NULL;
        // SAFETY: `self.desc_pool` and `set_layout` are live.
        let r = unsafe {
            (self.ctx.dev_fn.allocate_descriptor_sets)(
                self.ctx.device,
                &raw const ds_ai,
                &raw mut set,
            )
        };
        vk::vk_ok(r).map_err(|e| format!("vkAllocateDescriptorSets: {}", vk::vk_result_name(e)))?;
        Ok(set)
    }
}

impl Drop for ComputePipeline {
    fn drop(&mut self) {
        if self.poisoned {
            self.ctx.wait_device_idle();
        } else if !self.cmd_pool.is_null() || !self.fence.is_null() {
            self.ctx.wait_compute_queue_idle();
        }
        // SAFETY: queue/device is idle and per-stream handles belong to `self.ctx.device`.
        // Shared immutable compute objects are destroyed when the final `Arc<VkContext>` drops.
        unsafe {
            if !self.fence.is_null() {
                (self.ctx.dev_fn.destroy_fence)(self.ctx.device, self.fence, null());
            }
            if !self.cmd_pool.is_null() {
                (self.ctx.dev_fn.destroy_command_pool)(self.ctx.device, self.cmd_pool, null());
            }
            if !self.desc_pool.is_null() {
                (self.ctx.dev_fn.destroy_descriptor_pool)(self.ctx.device, self.desc_pool, null());
            }
        }
    }
}

fn ensure_sampler(
    ctx: &VkContext,
    objs: &mut SharedComputeObjects,
) -> Result<vk::VkSampler, String> {
    if !objs.sampler.is_null() {
        return Ok(objs.sampler);
    }
    let samp_ci = vk::VkSamplerCreateInfo {
        mag_filter: vk::VK_FILTER_LINEAR,
        min_filter: vk::VK_FILTER_LINEAR,
        mipmap_mode: vk::VK_SAMPLER_MIPMAP_MODE_NEAREST,
        address_mode_u: vk::VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        address_mode_v: vk::VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        address_mode_w: vk::VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        max_lod: 0.0,
        border_color: vk::VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
        unnormalized_coordinates: vk::VK_FALSE,
        ..Default::default()
    };
    let mut sampler = vk::VkSampler::NULL;
    // SAFETY: `ctx.device` is live and `samp_ci` lives on stack.
    let r = unsafe {
        (ctx.dev_fn.create_sampler)(ctx.device, &raw const samp_ci, null(), &raw mut sampler)
    };
    vk::vk_ok(r).map_err(|e| format!("vkCreateSampler: {}", vk::vk_result_name(e)))?;
    objs.sampler = sampler;
    Ok(sampler)
}

fn ensure_rgb_pipeline(
    ctx: &VkContext,
    objs: &mut SharedComputeObjects,
    path: OutputShaderPath,
) -> Result<
    (
        vk::VkDescriptorSetLayout,
        vk::VkPipelineLayout,
        vk::VkPipeline,
    ),
    String,
> {
    let sampler = ensure_sampler(ctx, objs)?;
    if objs.rgb_set_layout.is_null() {
        let bindings = [
            vk::VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptor_type: vk::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                descriptor_count: 1,
                stage_flags: vk::VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: &raw const sampler,
            },
            vk::VkDescriptorSetLayoutBinding {
                binding: 1,
                descriptor_type: vk::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                descriptor_count: 1,
                stage_flags: vk::VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: &raw const sampler,
            },
            vk::VkDescriptorSetLayoutBinding {
                binding: 2,
                descriptor_type: vk::VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                descriptor_count: 1,
                stage_flags: vk::VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
        ];
        let dsl_ci = vk::VkDescriptorSetLayoutCreateInfo {
            binding_count: bindings.len() as u32,
            p_bindings: bindings.as_ptr(),
            ..Default::default()
        };
        let mut set_layout = vk::VkDescriptorSetLayout::NULL;
        // SAFETY: `dsl_ci` and `bindings` live on stack; `sampler` is live.
        let r = unsafe {
            (ctx.dev_fn.create_descriptor_set_layout)(
                ctx.device,
                &raw const dsl_ci,
                null(),
                &raw mut set_layout,
            )
        };
        vk::vk_ok(r)
            .map_err(|e| format!("vkCreateDescriptorSetLayout: {}", vk::vk_result_name(e)))?;
        objs.rgb_set_layout = set_layout;
    }

    if objs.rgb_pipe_layout.is_null() {
        let push_range = vk::VkPushConstantRange {
            stage_flags: vk::VK_SHADER_STAGE_COMPUTE_BIT,
            offset: 0,
            size: 128,
        };
        let pl_ci = vk::VkPipelineLayoutCreateInfo {
            set_layout_count: 1,
            p_set_layouts: &raw const objs.rgb_set_layout,
            push_constant_range_count: 1,
            p_push_constant_ranges: &raw const push_range,
            ..Default::default()
        };
        let mut pipe_layout = vk::VkPipelineLayout::NULL;
        // SAFETY: `pl_ci`, `objs.rgb_set_layout`, and `push_range` are live.
        let r = unsafe {
            (ctx.dev_fn.create_pipeline_layout)(
                ctx.device,
                &raw const pl_ci,
                null(),
                &raw mut pipe_layout,
            )
        };
        vk::vk_ok(r).map_err(|e| format!("vkCreatePipelineLayout: {}", vk::vk_result_name(e)))?;
        objs.rgb_pipe_layout = pipe_layout;
    }

    let pipe = match path {
        OutputShaderPath::Rgba8 => {
            if let Some(p) = objs.pipe_rgba8 {
                p
            } else {
                let p = create_compute_pipeline(ctx, objs.rgb_pipe_layout, YUV_TO_RGB_RGBA8_SPV)?;
                objs.pipe_rgba8 = Some(p);
                p
            }
        }
        OutputShaderPath::FormatlessBgra => {
            if !ctx.ext.storage_write_without_format {
                return Err("formatless compute pipeline unavailable on this device".to_owned());
            }
            if let Some(p) = objs.pipe_formatless {
                p
            } else {
                let p =
                    create_compute_pipeline(ctx, objs.rgb_pipe_layout, YUV_TO_RGB_FORMATLESS_SPV)?;
                objs.pipe_formatless = Some(p);
                p
            }
        }
    };
    Ok((objs.rgb_set_layout, objs.rgb_pipe_layout, pipe))
}

fn ensure_nv12_pipeline(
    ctx: &VkContext,
    objs: &mut SharedComputeObjects,
) -> Result<
    (
        vk::VkDescriptorSetLayout,
        vk::VkPipelineLayout,
        vk::VkPipeline,
    ),
    String,
> {
    if !ctx.ext.storage_image_extended_formats {
        return Err("NV12 compute pipeline requires shaderStorageImageExtendedFormats".to_owned());
    }
    let sampler = ensure_sampler(ctx, objs)?;
    if objs.nv12_set_layout.is_null() {
        let bindings = [
            vk::VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptor_type: vk::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                descriptor_count: 1,
                stage_flags: vk::VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: &raw const sampler,
            },
            vk::VkDescriptorSetLayoutBinding {
                binding: 1,
                descriptor_type: vk::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                descriptor_count: 1,
                stage_flags: vk::VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: &raw const sampler,
            },
            vk::VkDescriptorSetLayoutBinding {
                binding: 2,
                descriptor_type: vk::VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                descriptor_count: 1,
                stage_flags: vk::VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
            vk::VkDescriptorSetLayoutBinding {
                binding: 3,
                descriptor_type: vk::VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                descriptor_count: 1,
                stage_flags: vk::VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: null(),
            },
        ];
        let dsl_ci = vk::VkDescriptorSetLayoutCreateInfo {
            binding_count: bindings.len() as u32,
            p_bindings: bindings.as_ptr(),
            ..Default::default()
        };
        let mut set_layout = vk::VkDescriptorSetLayout::NULL;
        // SAFETY: `dsl_ci` and `bindings` live on stack; `sampler` is live.
        let r = unsafe {
            (ctx.dev_fn.create_descriptor_set_layout)(
                ctx.device,
                &raw const dsl_ci,
                null(),
                &raw mut set_layout,
            )
        };
        vk::vk_ok(r).map_err(|e| {
            format!(
                "vkCreateDescriptorSetLayout (nv12): {}",
                vk::vk_result_name(e)
            )
        })?;
        objs.nv12_set_layout = set_layout;
    }

    if objs.nv12_pipe_layout.is_null() {
        let push_range = vk::VkPushConstantRange {
            stage_flags: vk::VK_SHADER_STAGE_COMPUTE_BIT,
            offset: 0,
            size: 80,
        };
        let pl_ci = vk::VkPipelineLayoutCreateInfo {
            set_layout_count: 1,
            p_set_layouts: &raw const objs.nv12_set_layout,
            push_constant_range_count: 1,
            p_push_constant_ranges: &raw const push_range,
            ..Default::default()
        };
        let mut pipe_layout = vk::VkPipelineLayout::NULL;
        // SAFETY: `pl_ci`, `objs.nv12_set_layout`, and `push_range` are live.
        let r = unsafe {
            (ctx.dev_fn.create_pipeline_layout)(
                ctx.device,
                &raw const pl_ci,
                null(),
                &raw mut pipe_layout,
            )
        };
        vk::vk_ok(r)
            .map_err(|e| format!("vkCreatePipelineLayout (nv12): {}", vk::vk_result_name(e)))?;
        objs.nv12_pipe_layout = pipe_layout;
    }

    let pipe = if let Some(p) = objs.pipe_nv12 {
        p
    } else {
        let p = create_compute_pipeline(ctx, objs.nv12_pipe_layout, YUV_TO_NV12_SPV)?;
        objs.pipe_nv12 = Some(p);
        p
    };
    Ok((objs.nv12_set_layout, objs.nv12_pipe_layout, pipe))
}

fn create_compute_pipeline(
    ctx: &VkContext,
    layout: vk::VkPipelineLayout,
    spv: &[u32],
) -> Result<vk::VkPipeline, String> {
    let sm_ci = vk::VkShaderModuleCreateInfo {
        code_size: std::mem::size_of_val(spv),
        p_code: spv.as_ptr(),
        ..Default::default()
    };
    let mut module = vk::VkShaderModule::NULL;
    // SAFETY: `spv` is aligned `u32` SPIR-V bytecode with exact byte length `code_size`.
    let r = unsafe {
        (ctx.dev_fn.create_shader_module)(ctx.device, &raw const sm_ci, null(), &raw mut module)
    };
    vk::vk_ok(r).map_err(|e| format!("vkCreateShaderModule: {}", vk::vk_result_name(e)))?;

    let cp_ci = vk::VkComputePipelineCreateInfo {
        stage: vk::VkPipelineShaderStageCreateInfo {
            stage: vk::VK_SHADER_STAGE_COMPUTE_BIT,
            module,
            p_name: c"main".as_ptr(),
            ..Default::default()
        },
        layout,
        ..Default::default()
    };
    let mut pipe = vk::VkPipeline::NULL;
    // SAFETY: `module` and `layout` are live; entry point `"main"` matches `yuv_to_rgb.comp`.
    let r = unsafe {
        (ctx.dev_fn.create_compute_pipelines)(
            ctx.device,
            vk::VkPipelineCache::NULL,
            1,
            &raw const cp_ci,
            null(),
            &raw mut pipe,
        )
    };
    // SAFETY: shader module is no longer needed once pipeline compilation finishes.
    unsafe { (ctx.dev_fn.destroy_shader_module)(ctx.device, module, null()) };
    vk::vk_ok(r).map_err(|e| format!("vkCreateComputePipelines: {}", vk::vk_result_name(e)))?;
    Ok(pipe)
}

#[allow(clippy::too_many_arguments)]
fn simple_image_barrier(
    image: vk::VkImage,
    src_stage: vk::VkFlags64,
    src_access: vk::VkFlags64,
    dst_stage: vk::VkFlags64,
    dst_access: vk::VkFlags64,
    old_layout: vk::VkImageLayout,
    new_layout: vk::VkImageLayout,
    src_qf: u32,
    dst_qf: u32,
) -> vk::VkImageMemoryBarrier2 {
    vk::VkImageMemoryBarrier2 {
        src_stage_mask: src_stage,
        src_access_mask: src_access,
        dst_stage_mask: dst_stage,
        dst_access_mask: dst_access,
        old_layout,
        new_layout,
        src_queue_family_index: src_qf,
        dst_queue_family_index: dst_qf,
        image,
        subresource_range: vk::VkImageSubresourceRange {
            aspect_mask: vk::VK_IMAGE_ASPECT_COLOR_BIT,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        },
        ..Default::default()
    }
}

fn emit_image_barriers(
    ctx: &VkContext,
    cmd_buf: vk::VkCommandBuffer,
    barriers: &[vk::VkImageMemoryBarrier2],
) {
    if barriers.is_empty() {
        return;
    }
    let dep = vk::VkDependencyInfo {
        image_memory_barrier_count: barriers.len() as u32,
        p_image_memory_barriers: barriers.as_ptr(),
        ..Default::default()
    };
    // SAFETY: `cmd_buf` is recording and `barriers` slice is live for the call.
    unsafe { (ctx.dev_fn.cmd_pipeline_barrier2)(cmd_buf, &raw const dep) };
}

fn plane_copy_region(
    aspect_mask: vk::VkFlags,
    src_layer: u32,
    width: u32,
    height: u32,
) -> vk::VkImageCopy {
    vk::VkImageCopy {
        src_subresource: vk::VkImageSubresourceLayers {
            aspect_mask,
            mip_level: 0,
            base_array_layer: src_layer,
            layer_count: 1,
        },
        src_offset: vk::VkOffset3D { x: 0, y: 0, z: 0 },
        dst_subresource: vk::VkImageSubresourceLayers {
            aspect_mask,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        },
        dst_offset: vk::VkOffset3D { x: 0, y: 0, z: 0 },
        extent: vk::VkExtent3D {
            width,
            height,
            depth: 1,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_req() -> ConvertRequest {
        ConvertRequest {
            target: DisplayTarget::DpbSlot(0),
            crop_x: 0,
            crop_y: 0,
            crop_w: 1920,
            crop_h: 1080,
            dst_w: 1920,
            dst_h: 1080,
            sub_x: 2,
            sub_y: 2,
            bit_depth: 8,
            full_range: false,
            matrix: ColorMatrix::Bt709,
            siting: ChromaSiting::Left,
            flip_y: false,
        }
    }

    #[test]
    fn direct_copy_nv12_bypass_checks_all_preconditions() {
        let mut r = base_req();
        assert!(can_direct_copy_nv12_params(
            &r, 1920, 1088, 1920, 1080, true, true
        ));

        // Even non-zero crop origin is allowed when inside backed extent.
        r.crop_x = 4;
        r.crop_y = 2;
        r.crop_w = 1916;
        r.crop_h = 1076;
        assert!(can_direct_copy_nv12_params(
            &r, 1920, 1088, 1916, 1076, true, true
        ));

        // Odd crop origin or odd extent forces compute path.
        r.crop_x = 3;
        assert!(!can_direct_copy_nv12_params(
            &r, 1920, 1088, 1916, 1076, true, true
        ));
        r = base_req();
        r.crop_w = 1919;
        assert!(!can_direct_copy_nv12_params(
            &r, 1920, 1088, 1919, 1080, true, true
        ));

        // Downscaled, 10-bit, 4:2:2, Mono, Identity, flip_y, or missing transfer flags -> compute.
        r = base_req();
        assert!(!can_direct_copy_nv12_params(
            &r, 1920, 1088, 1280, 720, true, true
        ));
        r.bit_depth = 10;
        assert!(!can_direct_copy_nv12_params(
            &r, 1920, 1088, 1920, 1080, true, true
        ));
        r = base_req();
        r.sub_y = 1;
        assert!(!can_direct_copy_nv12_params(
            &r, 1920, 1088, 1920, 1080, true, true
        ));
        r = base_req();
        r.matrix = ColorMatrix::Mono;
        assert!(!can_direct_copy_nv12_params(
            &r, 1920, 1088, 1920, 1080, true, true
        ));
        r = base_req();
        r.flip_y = true;
        assert!(!can_direct_copy_nv12_params(
            &r, 1920, 1088, 1920, 1080, true, true
        ));
        r = base_req();
        assert!(!can_direct_copy_nv12_params(
            &r, 1920, 1088, 1920, 1080, false, true
        ));
        assert!(!can_direct_copy_nv12_params(
            &r, 1920, 1088, 1920, 1080, true, false
        ));
        // Out-of-bounds crop rejected cleanly.
        assert!(!can_direct_copy_nv12_params(
            &r, 1918, 1088, 1920, 1080, true, true
        ));

        // 4:3 2560x1920 snapped native (e.g. <= 1.5x to 1440p) takes direct QF3 copy,
        // while > 1.5x downscale or 10-bit 4K/1440p stays on QF2 compute downscale.
        r = base_req();
        r.crop_w = 2560;
        r.crop_h = 1920;
        r.dst_w = 2560;
        r.dst_h = 1920;
        assert!(can_direct_copy_nv12_params(
            &r, 2560, 1920, 2560, 1920, true, true
        ));
        assert!(!can_direct_copy_nv12_params(
            &r, 2560, 1920, 1280, 960, true, true
        ));
        r.bit_depth = 10;
        assert!(!can_direct_copy_nv12_params(
            &r, 2560, 1920, 2560, 1920, true, true
        ));
    }
}
