//! Vulkan 1.3 device, queue selection, DRM render-node matching, and tracked
//! memory allocation for Vulkan Video decoding + compute color conversion.
//!
//! Intentionally free of any `noshare-cover`-specific ABI types so the module
//! can be shared verbatim across repositories.

use std::ffi::{CStr, c_char, c_void};
use std::os::unix::fs::MetadataExt;
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use vk_sys as vk;

/// Khronos `VkDriverId` values used solely for documented driver-conformance quirks.
pub const VK_DRIVER_ID_MESA_RADV: i32 = 3;
pub const VK_DRIVER_ID_NVIDIA_PROPRIETARY: i32 = 4;
pub const VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA: i32 = 6;

/// Bitmask of all four supported Vulkan Video decode codec operations.
pub const ALL_DECODE_CODEC_OPS: vk::VkFlags = vk::VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR
    | vk::VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR
    | vk::VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR
    | vk::VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR;

/// Linux DRM major/minor device number pair identifying a GPU render/primary node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrmNodeId {
    pub major: i64,
    pub minor: i64,
}

/// Extract DRM major/minor numbers from a `st_rdev` / `dev_t` value.
#[inline]
pub fn drm_node_id_from_dev(dev: u64) -> DrmNodeId {
    let raw = dev as libc::dev_t;
    DrmNodeId {
        major: libc::major(raw) as i64,
        minor: libc::minor(raw) as i64,
    }
}

/// Resolve DRM major/minor numbers by `stat`ing a device path (e.g. `/dev/dri/renderD128`).
pub fn drm_node_id_from_path(path: &str) -> Result<DrmNodeId, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("stat {path}: {e}"))?;
    Ok(drm_node_id_from_dev(meta.rdev()))
}

/// Check whether a Vulkan physical device's `VK_EXT_physical_device_drm` properties
/// match a requested DRM render or primary node.
#[inline]
pub fn match_drm_node(props: &vk::VkPhysicalDeviceDrmPropertiesEXT, want: DrmNodeId) -> bool {
    let render_match = props.has_render != 0
        && props.render_major == want.major
        && props.render_minor == want.minor;
    let primary_match = props.has_primary != 0
        && props.primary_major == want.major
        && props.primary_minor == want.minor;
    render_match || primary_match
}

/// Enabled Vulkan device extensions and key features on a [`VkContext`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VkExtensions {
    pub video_queue: bool,
    pub video_decode_queue: bool,
    pub video_decode_h264: bool,
    pub video_decode_h265: bool,
    pub video_decode_av1: bool,
    pub video_decode_vp9: bool,
    pub video_maintenance2: bool,
    pub external_memory_fd: bool,
    pub external_memory_dma_buf: bool,
    pub image_drm_format_modifier: bool,
    pub queue_family_foreign: bool,
    pub physical_device_drm: bool,
    pub storage_write_without_format: bool,
    pub storage_image_extended_formats: bool,
}

/// Driver identification metadata queried from `VkPhysicalDeviceProperties2`.
#[derive(Clone, Default)]
pub struct VkDriverInfo {
    pub driver_id: i32,
    pub driver_name: String,
    pub driver_info: String,
    pub conformance_version: vk::VkConformanceVersion,
    pub device_name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_uuid: [u8; vk::VK_UUID_SIZE],
    pub driver_uuid: [u8; vk::VK_UUID_SIZE],
}

impl std::fmt::Debug for VkDriverInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VkDriverInfo")
            .field("driver_id", &self.driver_id)
            .field("driver_name", &self.driver_name)
            .field("driver_info", &self.driver_info)
            .field(
                "conformance_version",
                &(
                    self.conformance_version.major,
                    self.conformance_version.minor,
                    self.conformance_version.subminor,
                    self.conformance_version.patch,
                ),
            )
            .field("device_name", &self.device_name)
            .field("vendor_id", &self.vendor_id)
            .field("device_id", &self.device_id)
            .field("device_uuid", &self.device_uuid)
            .field("driver_uuid", &self.driver_uuid)
            .finish()
    }
}

impl VkDriverInfo {
    /// Whether the driver requires the standard FFmpeg Vulkan Video AV1 `OrderHints`
    /// conformance workaround (conformance version strictly below `1.3.8.3`).
    #[inline]
    pub fn av1_order_hints_quirk(&self) -> bool {
        self.driver_id == VK_DRIVER_ID_NVIDIA_PROPRIETARY
            && (
                self.conformance_version.major,
                self.conformance_version.minor,
                self.conformance_version.subminor,
                self.conformance_version.patch,
            ) < (1, 3, 8, 3)
    }

    /// Whether this Vulkan physical device's `(driver_uuid, device_uuid)` matches the
    /// OpenGL context's `GL_EXT_memory_object` UUIDs (mandatory before `OPAQUE_FD` import).
    /// Rejects all-zero UUIDs as unpopulated/invalid.
    #[inline]
    pub fn matches_gl_uuid(&self, gl_driver: &[u8; 16], gl_devices: &[[u8; 16]]) -> bool {
        self.driver_uuid != [0u8; 16]
            && self.device_uuid != [0u8; 16]
            && self.driver_uuid == *gl_driver
            && gl_devices.contains(&self.device_uuid)
    }
}

/// Pure-CPU queue family summary used by [`select_queue_families`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueueFamilySummary {
    pub queue_flags: vk::VkFlags,
    pub queue_count: u32,
    pub video_codec_ops: vk::VkFlags,
    pub query_result_status: bool,
}

/// Selected `(decode_qf, compute_qf)` pair from [`select_queue_families`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelectedQueues {
    pub decode_qf: u32,
    pub compute_qf: u32,
    pub decode_codec_ops: vk::VkFlags,
    pub decode_query_result_status: bool,
    /// True when `decode_qf` supports `vkCmdCopyImage` (`VK_QUEUE_TRANSFER_BIT`, or
    /// implicitly via `VK_QUEUE_GRAPHICS_BIT` / `VK_QUEUE_COMPUTE_BIT`), allowing
    /// 1:1 NV12 copy directly on `decode_queue` with zero QFOT and zero compute wakeup.
    pub decode_supports_transfer: bool,
    /// True when `decode_qf` supports `VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL`
    /// (`VK_QUEUE_GRAPHICS_BIT` or `VK_QUEUE_COMPUTE_BIT`).
    pub decode_supports_shader_read_layout: bool,
}

/// Select a `VIDEO_DECODE` queue family supporting `required_codec_op` and a `COMPUTE`
/// queue family from enumerated queue properties using the default (non-NVIDIA) preference.
pub fn select_queue_families(
    families: &[QueueFamilySummary],
    required_codec_op: vk::VkFlags,
) -> Option<SelectedQueues> {
    select_queue_families_for_driver(families, required_codec_op, 0)
}

/// Select a `VIDEO_DECODE` queue family supporting `required_codec_op` and a `COMPUTE`
/// queue family from enumerated queue properties, accounting for driver-specific queue
/// VRAM behavior.
///
/// Compute family preference:
/// - Always prefers a unified family (`qf == decode_qf`, zero queue-family ownership transfers).
/// - On `VK_DRIVER_ID_NVIDIA_PROPRIETARY`: prefers a dedicated `COMPUTE | TRANSFER` family
///   without `GRAPHICS` (avoids allocating NVIDIA's 3D GRCTX VRAM), falling back to any
///   non-`GRAPHICS` `COMPUTE` family, then universal `GRAPHICS | COMPUTE`.
/// - On RADV, ANV, and other drivers: prefers universal `GRAPHICS | COMPUTE`, then any `COMPUTE`.
pub fn select_queue_families_for_driver(
    families: &[QueueFamilySummary],
    required_codec_op: vk::VkFlags,
    driver_id: i32,
) -> Option<SelectedQueues> {
    let mut decode_pick: Option<(u32, QueueFamilySummary, u32)> = None;
    for (idx, fam) in families.iter().enumerate() {
        if fam.queue_count == 0 {
            continue;
        }
        let has_decode = (fam.queue_flags & vk::VK_QUEUE_VIDEO_DECODE_BIT_KHR) != 0;
        let has_codec = (fam.video_codec_ops & required_codec_op) == required_codec_op;
        if has_decode && has_codec {
            let codec_count = (fam.video_codec_ops & ALL_DECODE_CODEC_OPS).count_ones();
            let prefer = match decode_pick {
                None => true,
                Some((_, cur, cur_count)) => {
                    if codec_count != cur_count {
                        codec_count > cur_count
                    } else {
                        // Prefer a family that also has COMPUTE (avoids QFOT) or supports status queries.
                        let cur_both = (cur.queue_flags & vk::VK_QUEUE_COMPUTE_BIT) != 0;
                        let new_both = (fam.queue_flags & vk::VK_QUEUE_COMPUTE_BIT) != 0;
                        (!cur_both && new_both)
                            || (cur_both == new_both
                                && !cur.query_result_status
                                && fam.query_result_status)
                    }
                }
            };
            if prefer {
                decode_pick = Some((idx as u32, *fam, codec_count));
            }
        }
    }
    let (decode_qf, decode_fam, _) = decode_pick?;

    let prefer_dedicated_compute = driver_id == VK_DRIVER_ID_NVIDIA_PROPRIETARY;
    let mut compute_qf: Option<u32> = None;
    let mut compute_rank: u8 = 0;
    for (idx, fam) in families.iter().enumerate() {
        if fam.queue_count == 0 || (fam.queue_flags & vk::VK_QUEUE_COMPUTE_BIT) == 0 {
            continue;
        }
        let qf = idx as u32;
        let has_graphics = (fam.queue_flags & vk::VK_QUEUE_GRAPHICS_BIT) != 0;
        let has_transfer = (fam.queue_flags & vk::VK_QUEUE_TRANSFER_BIT) != 0;
        let rank = if qf == decode_qf {
            4
        } else if prefer_dedicated_compute {
            if !has_graphics && has_transfer {
                3
            } else if !has_graphics {
                2
            } else {
                1
            }
        } else if has_graphics {
            2
        } else {
            1
        };
        if rank > compute_rank {
            compute_rank = rank;
            compute_qf = Some(qf);
        }
    }

    let decode_supports_shader_read_layout =
        (decode_fam.queue_flags & (vk::VK_QUEUE_GRAPHICS_BIT | vk::VK_QUEUE_COMPUTE_BIT)) != 0;
    let decode_supports_transfer = decode_supports_shader_read_layout
        || (decode_fam.queue_flags & vk::VK_QUEUE_TRANSFER_BIT) != 0;

    Some(SelectedQueues {
        decode_qf,
        compute_qf: compute_qf?,
        decode_codec_ops: decode_fam.video_codec_ops,
        decode_query_result_status: decode_fam.query_result_status,
        decode_supports_transfer,
        decode_supports_shader_read_layout,
    })
}

/// Pure-CPU union of supported decode codec operations across every non-empty
/// `VK_QUEUE_VIDEO_DECODE_BIT_KHR` queue family on a physical device.
pub fn union_decode_codec_ops(families: &[QueueFamilySummary]) -> vk::VkFlags {
    let mut ops = 0;
    for fam in families {
        if fam.queue_count > 0 && (fam.queue_flags & vk::VK_QUEUE_VIDEO_DECODE_BIT_KHR) != 0 {
            ops |= fam.video_codec_ops & ALL_DECODE_CODEC_OPS;
        }
    }
    ops
}

/// Pure-CPU memory-type search matching `type_bits` with `required` and `preferred` flags.
pub fn find_memory_type_in(
    mem_props: &vk::VkPhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: vk::VkFlags,
    preferred: vk::VkFlags,
) -> Option<u32> {
    let count = (mem_props.memory_type_count as usize).min(vk::VK_MAX_MEMORY_TYPES);
    let want_both = required | preferred;
    if preferred != 0 {
        for (i, mt) in mem_props.memory_types.iter().enumerate().take(count) {
            if (type_bits & (1u32 << i)) != 0 && (mt.property_flags & want_both) == want_both {
                return Some(i as u32);
            }
        }
    }
    for (i, mt) in mem_props.memory_types.iter().enumerate().take(count) {
        if (type_bits & (1u32 << i)) != 0 && (mt.property_flags & required) == required {
            return Some(i as u32);
        }
    }
    None
}

/// Pure-CPU memory-type search matching `type_bits` and `required` flags, preferring
/// `preferred` flags while avoiding memory types carrying `avoided` flags (e.g.
/// `DEVICE_LOCAL` on host-visible staging buffers) unless no other type matches.
pub fn find_memory_type_avoiding_in(
    mem_props: &vk::VkPhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: vk::VkFlags,
    preferred: vk::VkFlags,
    avoided: vk::VkFlags,
) -> Option<u32> {
    let count = (mem_props.memory_type_count as usize).min(vk::VK_MAX_MEMORY_TYPES);
    let want_both = required | preferred;
    if avoided != 0 {
        if preferred != 0 {
            for (i, mt) in mem_props.memory_types.iter().enumerate().take(count) {
                if (type_bits & (1u32 << i)) != 0
                    && (mt.property_flags & want_both) == want_both
                    && (mt.property_flags & avoided) == 0
                {
                    return Some(i as u32);
                }
            }
        }
        for (i, mt) in mem_props.memory_types.iter().enumerate().take(count) {
            if (type_bits & (1u32 << i)) != 0
                && (mt.property_flags & required) == required
                && (mt.property_flags & avoided) == 0
            {
                return Some(i as u32);
            }
        }
    }
    find_memory_type_in(mem_props, type_bits, required, preferred)
}

/// Pure-CPU check whether `mem_type_idx` carries `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT`.
#[inline]
pub fn is_memory_device_local_in(
    mem_props: &vk::VkPhysicalDeviceMemoryProperties,
    mem_type_idx: u32,
) -> bool {
    let idx = mem_type_idx as usize;
    idx < (mem_props.memory_type_count as usize).min(vk::VK_MAX_MEMORY_TYPES)
        && (mem_props.memory_types[idx].property_flags & vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
            != 0
}

/// Immutable Vulkan compute objects shared across all compute pipelines on a [`VkContext`].
///
/// Each layout and SPIR-V pipeline is compiled lazily on first actual use and destroyed
/// inside [`VkContext::drop`] on the non-EGL teardown helper thread before `vkDestroyDevice`.
#[derive(Clone, Copy, Debug, Default)]
pub struct SharedComputeObjects {
    pub sampler: vk::VkSampler,
    pub rgb_set_layout: vk::VkDescriptorSetLayout,
    pub rgb_pipe_layout: vk::VkPipelineLayout,
    pub pipe_rgba8: Option<vk::VkPipeline>,
    pub pipe_formatless: Option<vk::VkPipeline>,
    pub nv12_set_layout: vk::VkDescriptorSetLayout,
    pub nv12_pipe_layout: vk::VkPipelineLayout,
    pub pipe_nv12: Option<vk::VkPipeline>,
}

/// Process-wide weak-reference pool sharing one `Arc<V>` per key `K`.
///
/// Never keeps a strong reference alive: dropping the final consumer `Arc<V>` destroys
/// `V` immediately (`0 MiB` on idle), and dead `Weak` slots are pruned lazily on lookup/insert.
pub struct ContextPool<K, V> {
    entries: Vec<(K, Weak<V>)>,
}

impl<K: PartialEq, V> ContextPool<K, V> {
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub fn get(&mut self, key: &K) -> Option<Arc<V>> {
        self.entries.retain(|(_, w)| w.strong_count() > 0);
        for (k, w) in &self.entries {
            if k == key
                && let Some(arc) = w.upgrade()
            {
                return Some(arc);
            }
        }
        None
    }

    pub fn insert(&mut self, key: K, val: &Arc<V>) {
        self.entries
            .retain(|(k, w)| k != &key && w.strong_count() > 0);
        self.entries.push((key, Arc::downgrade(val)));
    }
}

impl<K: PartialEq, V> Default for ContextPool<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

static VK_POOL: Mutex<ContextPool<Option<DrmNodeId>, VkContext>> = Mutex::new(ContextPool::new());

/// Live shared Vulkan 1.3 instance + logical device + synchronized decode/compute queues.
///
/// Shared across concurrent video covers via `Arc<VkContext>` and [`VK_POOL`]. Dropping the
/// last `Arc<VkContext>` destroys shared compute objects, `VkDevice`, and `VkInstance` on a
/// clean non-EGL helper thread so drivers release all device and instance VRAM (`0 MiB` idle).
pub struct VkContext {
    pub instance: vk::VkInstance,
    pub inst_fn: vk::InstanceFn,
    pub phys: vk::VkPhysicalDevice,
    pub device: vk::VkDevice,
    pub dev_fn: vk::DeviceFn,
    pub decode_qf: u32,
    pub decode_queue: vk::VkQueue,
    pub compute_qf: u32,
    pub compute_queue: vk::VkQueue,
    pub decode_codec_ops: vk::VkFlags,
    pub device_decode_codec_ops: vk::VkFlags,
    pub decode_query_result_status: bool,
    pub decode_supports_transfer: bool,
    pub decode_supports_shader_read_layout: bool,
    pub mem_props: vk::VkPhysicalDeviceMemoryProperties,
    pub limits: vk::VkPhysicalDeviceLimits,
    pub ext: VkExtensions,
    pub driver: VkDriverInfo,
    decode_queue_lock: Mutex<()>,
    compute_queue_lock: Mutex<()>,
    shared_compute: Mutex<Option<SharedComputeObjects>>,
    vram_bytes: AtomicU64,
}

// SAFETY: `VkContext` owns immutable Vulkan handles; host queue access is externally
// synchronized via `decode_queue_lock`/`compute_queue_lock`, shared compute init via
// `shared_compute`, and VRAM accounting via `AtomicU64`.
unsafe impl Send for VkContext {}
// SAFETY: all interior mutation uses `Mutex` (queues / shared compute) or `AtomicU64` (VRAM).
unsafe impl Sync for VkContext {}

struct InstanceGuard {
    instance: vk::VkInstance,
    destroy: Option<vk::PFN_vkDestroyInstance>,
}

impl Drop for InstanceGuard {
    fn drop(&mut self) {
        if !self.instance.is_null()
            && let Some(destroy) = self.destroy
        {
            // SAFETY: `self.instance` was created by `vkCreateInstance` and ownership
            // was not transferred out before an error occurred.
            unsafe { destroy(self.instance, null()) };
        }
    }
}

struct DeviceGuard {
    device: vk::VkDevice,
    destroy: Option<vk::PFN_vkDestroyDevice>,
}

impl Drop for DeviceGuard {
    fn drop(&mut self) {
        if !self.device.is_null()
            && let Some(destroy) = self.destroy
        {
            // SAFETY: `self.device` was created by `vkCreateDevice` and ownership
            // was not transferred out before an error occurred.
            unsafe { destroy(self.device, null()) };
        }
    }
}

fn codec_extension_for_op(op: vk::VkFlags) -> Result<&'static CStr, String> {
    match op {
        vk::VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR => {
            Ok(vk::VK_KHR_VIDEO_DECODE_H264_EXTENSION_NAME)
        }
        vk::VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR => {
            Ok(vk::VK_KHR_VIDEO_DECODE_H265_EXTENSION_NAME)
        }
        vk::VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR => {
            Ok(vk::VK_KHR_VIDEO_DECODE_AV1_EXTENSION_NAME)
        }
        vk::VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR => {
            Ok(vk::VK_KHR_VIDEO_DECODE_VP9_EXTENSION_NAME)
        }
        _ => Err(format!("unsupported Vulkan Video codec op 0x{op:x}")),
    }
}

fn cstr_from_array(buf: &[c_char]) -> String {
    let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    let bytes: Vec<u8> = buf[..len].iter().map(|&c| c as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

fn has_ext(exts: &[vk::VkExtensionProperties], target: &CStr) -> bool {
    let want = target.to_bytes();
    exts.iter().any(|e| {
        let len = e
            .extension_name
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(e.extension_name.len());
        len == want.len()
            && e.extension_name[..len]
                .iter()
                .zip(want.iter())
                .all(|(&a, &b)| (a as u8) == b)
    })
}

fn enumerate_device_exts(
    inst_fn: &vk::InstanceFn,
    phys: vk::VkPhysicalDevice,
) -> Result<Vec<vk::VkExtensionProperties>, String> {
    let mut count = 0u32;
    // SAFETY: valid physical device and count out-pointer.
    let r = unsafe {
        (inst_fn.enumerate_device_extension_properties)(phys, null(), &raw mut count, null_mut())
    };
    vk::vk_ok(r).map_err(|e| {
        format!(
            "vkEnumerateDeviceExtensionProperties count: {}",
            vk::vk_result_name(e)
        )
    })?;
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut out = vec![vk::VkExtensionProperties::default(); count as usize];
    // SAFETY: `out` has capacity `count` matching the prior count query.
    let r = unsafe {
        (inst_fn.enumerate_device_extension_properties)(
            phys,
            null(),
            &raw mut count,
            out.as_mut_ptr(),
        )
    };
    if r != vk::VK_SUCCESS && r != vk::VK_INCOMPLETE {
        return Err(format!(
            "vkEnumerateDeviceExtensionProperties: {}",
            vk::vk_result_name(r)
        ));
    }
    out.truncate(count as usize);
    Ok(out)
}

struct CandidateDevice {
    phys: vk::VkPhysicalDevice,
    score: u32,
    queues: SelectedQueues,
    all_decode_codec_ops: vk::VkFlags,
    driver: VkDriverInfo,
    limits: vk::VkPhysicalDeviceLimits,
    exts: Vec<vk::VkExtensionProperties>,
    has_drm_ext: bool,
    drm_matched: bool,
}

#[derive(Clone, Copy)]
struct VkTeardownHandles {
    instance: vk::VkInstance,
    destroy_instance: vk::PFN_vkDestroyInstance,
    device: vk::VkDevice,
    device_wait_idle: vk::PFN_vkDeviceWaitIdle,
    destroy_device: vk::PFN_vkDestroyDevice,
    shared_compute: Option<SharedComputeObjects>,
    destroy_pipeline: vk::PFN_vkDestroyPipeline,
    destroy_pipeline_layout: vk::PFN_vkDestroyPipelineLayout,
    destroy_descriptor_set_layout: vk::PFN_vkDestroyDescriptorSetLayout,
    destroy_sampler: vk::PFN_vkDestroySampler,
}

/// Run `f` synchronously on a fresh `pthread_create` worker thread so Vulkan ICDs that
/// touch EGL TLS never disturb a live `EGLContext` on the caller thread, and unlike
/// `std::thread::spawn`, no glibc `__cxa_thread_atexit` TLS destructor is registered on the
/// calling thread (allowing `dlclose(gpu-helper.so)` to unmap cleanly).
fn run_on_clean_thread<T, F>(name: &'static CStr, f: F) -> Result<T, String>
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    struct Payload<F, T> {
        name: *const c_char,
        f: Option<F>,
        out: Option<std::thread::Result<T>>,
    }

    extern "C" fn entry<F, T>(arg: *mut c_void) -> *mut c_void
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        // SAFETY: `arg` was allocated via `Box::into_raw` and is not reclaimed until after
        // `pthread_join` returns.
        let payload = unsafe { &mut *arg.cast::<Payload<F, T>>() };
        // SAFETY: `pthread_self()` is live and `payload.name` is a static NUL-terminated string.
        unsafe {
            let _ = libc::pthread_setname_np(libc::pthread_self(), payload.name);
        }
        if let Some(func) = payload.f.take() {
            payload.out = Some(std::panic::catch_unwind(std::panic::AssertUnwindSafe(func)));
        }
        null_mut()
    }

    let raw = Box::into_raw(Box::new(Payload {
        name: name.as_ptr(),
        f: Some(f),
        out: None,
    }));
    let mut tid: libc::pthread_t = 0;
    // SAFETY: `entry` matches the exact `pthread_create` ABI and exclusively owns `raw`
    // until `pthread_join` completes.
    let rc = unsafe { libc::pthread_create(&raw mut tid, null(), entry::<F, T>, raw.cast()) };
    if rc != 0 {
        // SAFETY: thread failed to spawn, so we still have exclusive ownership of `raw`.
        let mut payload = unsafe { Box::from_raw(raw) };
        return match payload.f.take() {
            Some(func) => Ok(func()),
            None => Err(format!("pthread_create failed with errno {rc}")),
        };
    }

    // SAFETY: `tid` is a live joinable thread spawned above.
    unsafe {
        let _ = libc::pthread_join(tid, null_mut());
    }
    // SAFETY: thread has joined; exclusive ownership of `raw` returns to the caller.
    let mut payload = unsafe { Box::from_raw(raw) };
    match payload.out.take() {
        Some(Ok(val)) => Ok(val),
        Some(Err(_)) => Err("Vulkan context helper thread panicked".to_owned()),
        None => Err("Vulkan context helper thread exited without result".to_owned()),
    }
}

impl VkTeardownHandles {
    fn destroy(self) {
        // SAFETY: `VkContext::drop` runs only after the last `Arc<VkContext>` is released,
        // meaning all child Vulkan objects have already been destroyed. Shared immutable
        // compute objects are destroyed after `vkDeviceWaitIdle` and before `vkDestroyDevice`,
        // then both `VkDevice` and `VkInstance` are destroyed so drivers release all VRAM.
        unsafe {
            if !self.device.is_null() {
                let _ = (self.device_wait_idle)(self.device);
                if let Some(sc) = self.shared_compute {
                    if let Some(p) = sc.pipe_nv12
                        && !p.is_null()
                    {
                        (self.destroy_pipeline)(self.device, p, null());
                    }
                    if let Some(p) = sc.pipe_formatless
                        && !p.is_null()
                    {
                        (self.destroy_pipeline)(self.device, p, null());
                    }
                    if let Some(p) = sc.pipe_rgba8
                        && !p.is_null()
                    {
                        (self.destroy_pipeline)(self.device, p, null());
                    }
                    if !sc.nv12_pipe_layout.is_null() {
                        (self.destroy_pipeline_layout)(self.device, sc.nv12_pipe_layout, null());
                    }
                    if !sc.rgb_pipe_layout.is_null() {
                        (self.destroy_pipeline_layout)(self.device, sc.rgb_pipe_layout, null());
                    }
                    if !sc.nv12_set_layout.is_null() {
                        (self.destroy_descriptor_set_layout)(
                            self.device,
                            sc.nv12_set_layout,
                            null(),
                        );
                    }
                    if !sc.rgb_set_layout.is_null() {
                        (self.destroy_descriptor_set_layout)(
                            self.device,
                            sc.rgb_set_layout,
                            null(),
                        );
                    }
                    if !sc.sampler.is_null() {
                        (self.destroy_sampler)(self.device, sc.sampler, null());
                    }
                }
                (self.destroy_device)(self.device, null());
            }
            if !self.instance.is_null() {
                (self.destroy_instance)(self.instance, null());
            }
        }
    }
}

impl VkContext {
    /// Open or reuse a pooled Vulkan 1.3 context on the GPU matching `render_dev` / `node_path`
    /// (or the best available GPU when both are `None`) with decode support for `required_codec_op`.
    ///
    /// Multiple concurrent covers on the same GPU share a single `VkInstance` + `VkDevice`
    /// (with all supported decode codec extensions enabled) via [`VK_POOL`], avoiding per-cover
    /// driver/context VRAM overhead. When the final `Arc<VkContext>` drops, the device and
    /// instance are torn down immediately (`0 MiB` on idle).
    ///
    /// Runs instance/device creation on a clean non-EGL helper thread so Vulkan ICDs that
    /// share thread-local state with EGL cannot disturb a live `EGLContext` bound on the
    /// caller's thread.
    pub fn open(
        render_dev: Option<u64>,
        node_path: Option<&str>,
        required_codec_op: vk::VkFlags,
    ) -> Result<Arc<Self>, String> {
        let _ = codec_extension_for_op(required_codec_op)?;
        let want_drm = match (render_dev, node_path) {
            (Some(dev), _) => Some(drm_node_id_from_dev(dev)),
            (None, Some(path)) if !path.is_empty() => Some(drm_node_id_from_path(path)?),
            _ => None,
        };

        let mut pool = VK_POOL.lock().unwrap_or_else(|e| e.into_inner());
        let mut had_cached = false;
        if let Some(ctx) = pool.get(&want_drm) {
            if ctx.supports_codec_op(required_codec_op) {
                return Ok(ctx);
            }
            if want_drm.is_some() && (ctx.device_decode_codec_ops & required_codec_op) == 0 {
                return Err(format!(
                    "{}: Vulkan device does not support decode op 0x{required_codec_op:x}",
                    ctx.driver.device_name
                ));
            }
            had_cached = true;
        }

        let created = run_on_clean_thread(c"vk-ctx", move || {
            Self::open_inline(want_drm, required_codec_op)
        })??;

        if !had_cached {
            pool.insert(want_drm, &created);
        }
        Ok(created)
    }

    fn open_inline(
        want_drm: Option<DrmNodeId>,
        required_codec_op: vk::VkFlags,
    ) -> Result<Arc<Self>, String> {
        let required_codec_ext = codec_extension_for_op(required_codec_op)?;

        let lib = vk::VkLibrary::open()?;
        if let Some(enum_ver) = lib.enumerate_instance_version {
            let mut api_ver = 0u32;
            // SAFETY: valid out-pointer.
            let r = unsafe { enum_ver(&raw mut api_ver) };
            if r == vk::VK_SUCCESS && api_ver < vk::VK_API_VERSION_1_3 {
                return Err(format!(
                    "Vulkan loader API version 0x{api_ver:x} < 1.3 required for Vulkan Video"
                ));
            }
        }

        let app_info = vk::VkApplicationInfo {
            p_application_name: c"vk-video-decode".as_ptr(),
            application_version: 1,
            p_engine_name: c"vk-video-decode".as_ptr(),
            engine_version: 1,
            api_version: vk::VK_API_VERSION_1_3,
            ..Default::default()
        };
        let inst_ci = vk::VkInstanceCreateInfo {
            p_application_info: &raw const app_info,
            ..Default::default()
        };
        let mut instance = vk::VkInstance::NULL;
        // SAFETY: `inst_ci` points to live stack `app_info`; no layers or WSI extensions.
        let r = unsafe { (lib.create_instance)(&raw const inst_ci, null(), &raw mut instance) };
        vk::vk_ok(r).map_err(|e| format!("vkCreateInstance: {}", vk::vk_result_name(e)))?;

        // SAFETY: `instance` was just created by `vkCreateInstance`.
        let inst_fn = unsafe { lib.load_instance(instance) }?;
        let mut inst_guard = InstanceGuard {
            instance,
            destroy: Some(inst_fn.destroy_instance),
        };

        if inst_fn.get_physical_device_video_capabilities_khr.is_none()
            || inst_fn
                .get_physical_device_video_format_properties_khr
                .is_none()
        {
            return Err("Vulkan instance missing KHR video capability entry points".to_owned());
        }

        let mut phys_count = 0u32;
        // SAFETY: live instance and valid count out-pointer.
        let r = unsafe {
            (inst_fn.enumerate_physical_devices)(instance, &raw mut phys_count, null_mut())
        };
        vk::vk_ok(r).map_err(|e| {
            format!(
                "vkEnumeratePhysicalDevices count: {}",
                vk::vk_result_name(e)
            )
        })?;
        if phys_count == 0 {
            return Err("no Vulkan physical devices found".to_owned());
        }
        let mut phys_list = vec![vk::VkPhysicalDevice::NULL; phys_count as usize];
        // SAFETY: `phys_list` has length `phys_count`.
        let r = unsafe {
            (inst_fn.enumerate_physical_devices)(
                instance,
                &raw mut phys_count,
                phys_list.as_mut_ptr(),
            )
        };
        if r != vk::VK_SUCCESS && r != vk::VK_INCOMPLETE {
            return Err(format!(
                "vkEnumeratePhysicalDevices: {}",
                vk::vk_result_name(r)
            ));
        }
        phys_list.truncate(phys_count as usize);

        let mut best: Option<CandidateDevice> = None;
        let mut last_skip_reason = String::new();

        for phys in &phys_list {
            let mut base_props = vk::VkPhysicalDeviceProperties::default();
            // SAFETY: Vulkan 1.0 core query valid for any physical device.
            unsafe { (inst_fn.get_physical_device_properties)(*phys, &raw mut base_props) };

            if base_props.api_version < vk::VK_API_VERSION_1_3 {
                last_skip_reason = format!(
                    "{}: Vulkan API < 1.3",
                    cstr_from_array(&base_props.device_name)
                );
                continue;
            }

            let exts = match enumerate_device_exts(&inst_fn, *phys) {
                Ok(e) => e,
                Err(err) => {
                    last_skip_reason = err;
                    continue;
                }
            };

            let has_drm_ext = has_ext(&exts, vk::VK_EXT_PHYSICAL_DEVICE_DRM_EXTENSION_NAME);
            let has_drv_props = base_props.api_version >= vk::vk_make_api_version(0, 1, 2, 0)
                || has_ext(&exts, vk::VK_KHR_DRIVER_PROPERTIES_EXTENSION_NAME);
            let mut drm_props = vk::VkPhysicalDeviceDrmPropertiesEXT::default();
            let mut drv_props = vk::VkPhysicalDeviceDriverProperties::default();
            // Core in Vulkan 1.1+; device is already verified >= Vulkan 1.3 above.
            let mut id_props = vk::VkPhysicalDeviceIDProperties::default();
            let mut props_next: *mut c_void = (&raw mut id_props).cast();
            if has_drm_ext {
                drm_props.p_next = props_next;
                props_next = (&raw mut drm_props).cast();
            }
            if has_drv_props {
                drv_props.p_next = props_next;
                props_next = (&raw mut drv_props).cast();
            }
            let mut props2 = vk::VkPhysicalDeviceProperties2 {
                p_next: props_next,
                ..Default::default()
            };
            // SAFETY: `props2` chains only core-1.1+/1.2+ structs and extensions advertised by `*phys`.
            unsafe { (inst_fn.get_physical_device_properties2)(*phys, &raw mut props2) };

            let drm_matched = if let Some(want) = want_drm {
                if has_drm_ext {
                    if !match_drm_node(&drm_props, want) {
                        continue;
                    }
                    true
                } else if phys_list.len() == 1 {
                    false
                } else {
                    continue;
                }
            } else {
                true
            };

            if !has_ext(&exts, vk::VK_KHR_VIDEO_QUEUE_EXTENSION_NAME)
                || !has_ext(&exts, vk::VK_KHR_VIDEO_DECODE_QUEUE_EXTENSION_NAME)
            {
                last_skip_reason = format!(
                    "{}: missing VK_KHR_video_decode_queue",
                    cstr_from_array(&props2.properties.device_name)
                );
                continue;
            }
            if !has_ext(&exts, required_codec_ext) {
                last_skip_reason = format!(
                    "{}: missing {}",
                    cstr_from_array(&props2.properties.device_name),
                    required_codec_ext.to_string_lossy()
                );
                continue;
            }

            // Enumerate queue families with video codec ops and query-result-status support.
            let mut qf_count = 0u32;
            // SAFETY: live physical device and count out-pointer.
            unsafe {
                (inst_fn.get_physical_device_queue_family_properties2)(
                    *phys,
                    &raw mut qf_count,
                    null_mut(),
                );
            }
            if qf_count == 0 {
                continue;
            }
            let n = qf_count as usize;
            let mut qf_props2 = vec![vk::VkQueueFamilyProperties2::default(); n];
            let mut qf_video = vec![vk::VkQueueFamilyVideoPropertiesKHR::default(); n];
            let mut qf_status = vec![vk::VkQueueFamilyQueryResultStatusPropertiesKHR::default(); n];
            for i in 0..n {
                qf_video[i].p_next = (&raw mut qf_status[i]).cast();
                qf_props2[i].p_next = (&raw mut qf_video[i]).cast();
            }
            // SAFETY: each `qf_props2[i]` chains `qf_video[i] -> qf_status[i]` backed by live Vecs.
            unsafe {
                (inst_fn.get_physical_device_queue_family_properties2)(
                    *phys,
                    &raw mut qf_count,
                    qf_props2.as_mut_ptr(),
                );
            }
            let summaries: Vec<QueueFamilySummary> = (0..n)
                .map(|i| QueueFamilySummary {
                    queue_flags: qf_props2[i].queue_family_properties.queue_flags,
                    queue_count: qf_props2[i].queue_family_properties.queue_count,
                    video_codec_ops: qf_video[i].video_codec_operations,
                    query_result_status: qf_status[i].query_result_status_support != 0,
                })
                .collect();

            let Some(queues) = select_queue_families_for_driver(
                &summaries,
                required_codec_op,
                drv_props.driver_id,
            ) else {
                last_skip_reason = format!(
                    "{}: no queue family supporting decode op 0x{required_codec_op:x} + compute",
                    cstr_from_array(&props2.properties.device_name)
                );
                continue;
            };
            let all_decode_codec_ops = union_decode_codec_ops(&summaries);

            let type_score = match props2.properties.device_type {
                vk::VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU => 30,
                vk::VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU => 20,
                vk::VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU => 10,
                _ => 1,
            };
            let score = type_score + if drm_matched { 100 } else { 0 };
            let replace = best.as_ref().is_none_or(|b| score > b.score);
            if replace {
                let driver = VkDriverInfo {
                    driver_id: drv_props.driver_id,
                    driver_name: cstr_from_array(&drv_props.driver_name),
                    driver_info: cstr_from_array(&drv_props.driver_info),
                    conformance_version: drv_props.conformance_version,
                    device_name: cstr_from_array(&props2.properties.device_name),
                    vendor_id: props2.properties.vendor_id,
                    device_id: props2.properties.device_id,
                    device_uuid: id_props.device_uuid,
                    driver_uuid: id_props.driver_uuid,
                };
                best = Some(CandidateDevice {
                    phys: *phys,
                    score,
                    queues,
                    all_decode_codec_ops,
                    driver,
                    limits: props2.properties.limits,
                    exts,
                    has_drm_ext,
                    drm_matched,
                });
            }
        }

        let cand = best.ok_or_else(|| {
            if last_skip_reason.is_empty() {
                "no compatible Vulkan Video GPU found".to_owned()
            } else {
                format!("no compatible Vulkan Video GPU: {last_skip_reason}")
            }
        })?;

        // Query supported device features on the chosen physical device and enable all
        // supported decode codecs so pooled covers of different codecs share one `VkDevice`.
        let adv_maint2 = has_ext(&cand.exts, vk::VK_KHR_VIDEO_MAINTENANCE_2_EXTENSION_NAME);
        let adv_h264 = has_ext(&cand.exts, vk::VK_KHR_VIDEO_DECODE_H264_EXTENSION_NAME);
        let adv_h265 = has_ext(&cand.exts, vk::VK_KHR_VIDEO_DECODE_H265_EXTENSION_NAME);
        let adv_av1 = has_ext(&cand.exts, vk::VK_KHR_VIDEO_DECODE_AV1_EXTENSION_NAME);
        let adv_vp9 = has_ext(&cand.exts, vk::VK_KHR_VIDEO_DECODE_VP9_EXTENSION_NAME);
        let need_vp9 = required_codec_op == vk::VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR;

        let mut feat13 = vk::VkPhysicalDeviceVulkan13Features::default();
        let mut feat_m2 = vk::VkPhysicalDeviceVideoMaintenance2FeaturesKHR::default();
        let mut feat_vp9 = vk::VkPhysicalDeviceVideoDecodeVP9FeaturesKHR::default();

        let mut tail: *mut c_void = (&raw mut feat13).cast();
        if adv_maint2 {
            feat_m2.p_next = tail;
            tail = (&raw mut feat_m2).cast();
        }
        if adv_vp9 {
            feat_vp9.p_next = tail;
            tail = (&raw mut feat_vp9).cast();
        }
        let mut avail_feats2 = vk::VkPhysicalDeviceFeatures2 {
            p_next: tail,
            ..Default::default()
        };
        // SAFETY: `avail_feats2` chains only extensions advertised by `cand.phys`.
        unsafe { (inst_fn.get_physical_device_features2)(cand.phys, &raw mut avail_feats2) };

        if feat13.synchronization2 == 0 {
            return Err(format!(
                "{}: Vulkan synchronization2 feature unsupported",
                cand.driver.device_name
            ));
        }
        if need_vp9 && (!adv_vp9 || feat_vp9.video_decode_vp9 == 0) {
            return Err(format!(
                "{}: videoDecodeVP9 feature unsupported",
                cand.driver.device_name
            ));
        }

        let enable_h264 = adv_h264
            && (cand.queues.decode_codec_ops & vk::VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR)
                != 0;
        let enable_h265 = adv_h265
            && (cand.queues.decode_codec_ops & vk::VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR)
                != 0;
        let enable_av1 = adv_av1
            && (cand.queues.decode_codec_ops & vk::VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR)
                != 0;
        let enable_vp9 = adv_vp9
            && feat_vp9.video_decode_vp9 != 0
            && (cand.queues.decode_codec_ops & vk::VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR)
                != 0;
        let enable_m2 = adv_maint2 && feat_m2.video_maintenance2 != 0;
        let enable_ext_mem_fd = has_ext(&cand.exts, vk::VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
        let enable_dma_buf = enable_ext_mem_fd
            && has_ext(
                &cand.exts,
                vk::VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
            );
        let enable_drm_mod = enable_dma_buf
            && has_ext(
                &cand.exts,
                vk::VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME,
            );
        let enable_foreign = has_ext(&cand.exts, vk::VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME);
        let enable_write_without_fmt = avail_feats2
            .features
            .shader_storage_image_write_without_format
            != 0;
        let enable_storage_ext_fmt =
            avail_feats2.features.shader_storage_image_extended_formats != 0;

        let mut enabled_ext_names: Vec<*const c_char> = Vec::with_capacity(13);
        enabled_ext_names.push(vk::VK_KHR_VIDEO_QUEUE_EXTENSION_NAME.as_ptr());
        enabled_ext_names.push(vk::VK_KHR_VIDEO_DECODE_QUEUE_EXTENSION_NAME.as_ptr());
        if enable_h264 {
            enabled_ext_names.push(vk::VK_KHR_VIDEO_DECODE_H264_EXTENSION_NAME.as_ptr());
        }
        if enable_h265 {
            enabled_ext_names.push(vk::VK_KHR_VIDEO_DECODE_H265_EXTENSION_NAME.as_ptr());
        }
        if enable_av1 {
            enabled_ext_names.push(vk::VK_KHR_VIDEO_DECODE_AV1_EXTENSION_NAME.as_ptr());
        }
        if enable_vp9 {
            enabled_ext_names.push(vk::VK_KHR_VIDEO_DECODE_VP9_EXTENSION_NAME.as_ptr());
        }
        if enable_m2 {
            enabled_ext_names.push(vk::VK_KHR_VIDEO_MAINTENANCE_2_EXTENSION_NAME.as_ptr());
        }
        if enable_ext_mem_fd {
            enabled_ext_names.push(vk::VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME.as_ptr());
        }
        if enable_dma_buf {
            enabled_ext_names.push(vk::VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME.as_ptr());
        }
        if enable_drm_mod {
            enabled_ext_names.push(vk::VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME.as_ptr());
        }
        if enable_foreign {
            enabled_ext_names.push(vk::VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME.as_ptr());
        }

        // Build minimal enabled-features pNext chain on the stack.
        let mut en_feat13 = vk::VkPhysicalDeviceVulkan13Features {
            synchronization2: vk::VK_TRUE,
            ..Default::default()
        };
        let mut en_m2 = vk::VkPhysicalDeviceVideoMaintenance2FeaturesKHR {
            video_maintenance2: vk::VK_TRUE,
            ..Default::default()
        };
        let mut en_vp9 = vk::VkPhysicalDeviceVideoDecodeVP9FeaturesKHR {
            video_decode_vp9: vk::VK_TRUE,
            ..Default::default()
        };
        let mut en_tail: *mut c_void = (&raw mut en_feat13).cast();
        if enable_m2 {
            en_m2.p_next = en_tail;
            en_tail = (&raw mut en_m2).cast();
        }
        if enable_vp9 {
            en_vp9.p_next = en_tail;
            en_tail = (&raw mut en_vp9).cast();
        }
        let mut en_feats2 = vk::VkPhysicalDeviceFeatures2 {
            p_next: en_tail,
            ..Default::default()
        };
        if enable_write_without_fmt {
            en_feats2.features.shader_storage_image_write_without_format = vk::VK_TRUE;
        }
        if enable_storage_ext_fmt {
            en_feats2.features.shader_storage_image_extended_formats = vk::VK_TRUE;
        }

        let priority = 1.0_f32;
        let mut queue_cis: [vk::VkDeviceQueueCreateInfo; 2] = [Default::default(); 2];
        let queue_ci_count = if cand.queues.decode_qf == cand.queues.compute_qf {
            queue_cis[0] = vk::VkDeviceQueueCreateInfo {
                queue_family_index: cand.queues.decode_qf,
                queue_count: 1,
                p_queue_priorities: &raw const priority,
                ..Default::default()
            };
            1
        } else {
            queue_cis[0] = vk::VkDeviceQueueCreateInfo {
                queue_family_index: cand.queues.decode_qf,
                queue_count: 1,
                p_queue_priorities: &raw const priority,
                ..Default::default()
            };
            queue_cis[1] = vk::VkDeviceQueueCreateInfo {
                queue_family_index: cand.queues.compute_qf,
                queue_count: 1,
                p_queue_priorities: &raw const priority,
                ..Default::default()
            };
            2
        };

        // Per VUID-VkDeviceCreateInfo-pNext-00373, `p_enabled_features` must be NULL
        // when `VkPhysicalDeviceFeatures2` is chained in `p_next`.
        let dev_ci = vk::VkDeviceCreateInfo {
            p_next: (&raw const en_feats2).cast(),
            queue_create_info_count: queue_ci_count,
            p_queue_create_infos: queue_cis.as_ptr(),
            enabled_extension_count: enabled_ext_names.len() as u32,
            pp_enabled_extension_names: enabled_ext_names.as_ptr(),
            p_enabled_features: null(),
            ..Default::default()
        };

        let mut device = vk::VkDevice::NULL;
        // SAFETY: `dev_ci` and all chained feature/queue/extension pointers stay live on stack.
        let r = unsafe {
            (inst_fn.create_device)(cand.phys, &raw const dev_ci, null(), &raw mut device)
        };
        vk::vk_ok(r).map_err(|e| {
            format!(
                "vkCreateDevice ({}): {}",
                cand.driver.device_name,
                vk::vk_result_name(e)
            )
        })?;

        // SAFETY: `device` was just created from `instance`.
        let dev_fn = unsafe { inst_fn.load_device(device) }?;
        let mut dev_guard = DeviceGuard {
            device,
            destroy: Some(dev_fn.destroy_device),
        };

        if !dev_fn.has_video_decode_fns() {
            return Err(format!(
                "{}: Vulkan Video decode device functions failed to resolve",
                cand.driver.device_name
            ));
        }

        let mut decode_queue = vk::VkQueue::NULL;
        let mut compute_queue = vk::VkQueue::NULL;
        // SAFETY: both queue families were created with `queue_count = 1`.
        unsafe {
            (dev_fn.get_device_queue)(device, cand.queues.decode_qf, 0, &raw mut decode_queue);
            (dev_fn.get_device_queue)(device, cand.queues.compute_qf, 0, &raw mut compute_queue);
        }

        let mut mem_props = vk::VkPhysicalDeviceMemoryProperties::default();
        // SAFETY: `cand.phys` is a valid physical device.
        unsafe { (inst_fn.get_physical_device_memory_properties)(cand.phys, &raw mut mem_props) };

        let ext = VkExtensions {
            video_queue: true,
            video_decode_queue: true,
            video_decode_h264: enable_h264,
            video_decode_h265: enable_h265,
            video_decode_av1: enable_av1,
            video_decode_vp9: enable_vp9,
            video_maintenance2: enable_m2,
            external_memory_fd: enable_ext_mem_fd,
            external_memory_dma_buf: enable_dma_buf,
            image_drm_format_modifier: enable_drm_mod,
            queue_family_foreign: enable_foreign,
            physical_device_drm: cand.has_drm_ext && cand.drm_matched,
            storage_write_without_format: enable_write_without_fmt,
            storage_image_extended_formats: enable_storage_ext_fmt,
        };

        let mut supported_ext_ops = 0;
        if adv_h264 {
            supported_ext_ops |= vk::VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR;
        }
        if adv_h265 {
            supported_ext_ops |= vk::VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR;
        }
        if adv_av1 {
            supported_ext_ops |= vk::VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR;
        }
        if adv_vp9 && feat_vp9.video_decode_vp9 != 0 {
            supported_ext_ops |= vk::VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR;
        }
        let device_decode_codec_ops = cand.all_decode_codec_ops & supported_ext_ops;

        // Transfer ownership out of guards into `VkContext`.
        dev_guard.device = vk::VkDevice::NULL;
        inst_guard.instance = vk::VkInstance::NULL;

        Ok(Arc::new(Self {
            instance,
            inst_fn,
            phys: cand.phys,
            device,
            dev_fn,
            decode_qf: cand.queues.decode_qf,
            decode_queue,
            compute_qf: cand.queues.compute_qf,
            compute_queue,
            decode_codec_ops: cand.queues.decode_codec_ops,
            device_decode_codec_ops,
            decode_query_result_status: cand.queues.decode_query_result_status,
            decode_supports_transfer: cand.queues.decode_supports_transfer,
            decode_supports_shader_read_layout: cand.queues.decode_supports_shader_read_layout,
            mem_props,
            limits: cand.limits,
            ext,
            driver: cand.driver,
            decode_queue_lock: Mutex::new(()),
            compute_queue_lock: Mutex::new(()),
            shared_compute: Mutex::new(None),
            vram_bytes: AtomicU64::new(0),
        }))
    }

    /// Whether this device and its decode queue family have `op` enabled and supported.
    #[inline]
    pub fn supports_codec_op(&self, op: vk::VkFlags) -> bool {
        let ext_ok = match op {
            vk::VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR => self.ext.video_decode_h264,
            vk::VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR => self.ext.video_decode_h265,
            vk::VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR => self.ext.video_decode_av1,
            vk::VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR => self.ext.video_decode_vp9,
            _ => false,
        };
        ext_ok && (self.decode_codec_ops & op) == op
    }

    /// Submit one `VkSubmitInfo2` on `decode_queue` while holding the decode queue mutex.
    ///
    /// # Safety
    /// All command buffers referenced by `submit` must be executable on `decode_qf` and
    /// `fence` must be an unsignaled, idle `VkFence` belonging to `self.device`.
    pub unsafe fn submit_decode_queue(
        &self,
        submit: &vk::VkSubmitInfo2,
        fence: vk::VkFence,
    ) -> vk::VkResult {
        let _guard = self
            .decode_queue_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // SAFETY: caller guarantees `submit` and `fence` validity; queue access is serialized.
        unsafe { (self.dev_fn.queue_submit2)(self.decode_queue, 1, submit, fence) }
    }

    /// Submit one `VkSubmitInfo2` on `compute_queue` while holding the compute queue mutex
    /// (or the shared decode queue mutex when `decode_qf == compute_qf`).
    ///
    /// # Safety
    /// All command buffers referenced by `submit` must be executable on `compute_qf` and
    /// `fence` must be an unsignaled, idle `VkFence` belonging to `self.device`.
    pub unsafe fn submit_compute_queue(
        &self,
        submit: &vk::VkSubmitInfo2,
        fence: vk::VkFence,
    ) -> vk::VkResult {
        let lock = if self.decode_qf == self.compute_qf {
            &self.decode_queue_lock
        } else {
            &self.compute_queue_lock
        };
        let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: caller guarantees `submit` and `fence` validity; queue access is serialized.
        unsafe { (self.dev_fn.queue_submit2)(self.compute_queue, 1, submit, fence) }
    }

    /// Wait for `decode_queue` to become idle while holding its queue synchronization lock.
    pub fn wait_decode_queue_idle(&self) {
        let _guard = self
            .decode_queue_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // SAFETY: `self.decode_queue` belongs to live `self.device` and is externally synchronized.
        unsafe {
            let _ = (self.dev_fn.queue_wait_idle)(self.decode_queue);
        }
    }

    /// Wait for `compute_queue` to become idle while holding its queue synchronization lock
    /// (sharing the decode lock when `decode_qf == compute_qf`).
    pub fn wait_compute_queue_idle(&self) {
        let lock = if self.decode_qf == self.compute_qf {
            &self.decode_queue_lock
        } else {
            &self.compute_queue_lock
        };
        let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: `self.compute_queue` belongs to live `self.device` and is externally synchronized.
        unsafe {
            let _ = (self.dev_fn.queue_wait_idle)(self.compute_queue);
        }
    }

    /// Wait for the entire logical device to become idle while holding both queue locks
    /// (satisfies Vulkan external-synchronization rules before tearing down poisoned handles).
    pub fn wait_device_idle(&self) {
        let _dec_guard = self
            .decode_queue_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _cmp_guard = if self.decode_qf != self.compute_qf {
            Some(
                self.compute_queue_lock
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()),
            )
        } else {
            None
        };
        // SAFETY: `self.device` is live and all device queues are externally synchronized above.
        unsafe {
            let _ = (self.dev_fn.device_wait_idle)(self.device);
        }
    }

    /// Access or lazily populate device-shared immutable compute layouts and SPIR-V pipelines
    /// under an internal mutex so only actually-used variants are compiled per device.
    pub fn with_shared_compute<R>(
        &self,
        f: impl FnOnce(&Self, &mut SharedComputeObjects) -> Result<R, String>,
    ) -> Result<R, String> {
        let mut guard = self
            .shared_compute
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let objs = guard.get_or_insert_with(SharedComputeObjects::default);
        f(self, objs)
    }

    /// Find a memory type index matching `type_bits`, requiring `required` flags and
    /// preferring `preferred` flags when available.
    #[inline]
    pub fn find_memory_type(
        &self,
        type_bits: u32,
        required: vk::VkFlags,
        preferred: vk::VkFlags,
    ) -> Option<u32> {
        find_memory_type_in(&self.mem_props, type_bits, required, preferred)
    }

    /// Find a memory type index matching `type_bits` and `required` flags, preferring
    /// `preferred` flags while avoiding memory types carrying `avoided` flags unless no
    /// non-avoided memory type matches.
    #[inline]
    pub fn find_memory_type_avoiding(
        &self,
        type_bits: u32,
        required: vk::VkFlags,
        preferred: vk::VkFlags,
        avoided: vk::VkFlags,
    ) -> Option<u32> {
        find_memory_type_avoiding_in(&self.mem_props, type_bits, required, preferred, avoided)
    }

    /// Whether memory type `mem_type_idx` is `DEVICE_LOCAL` (counted in [`Self::vram_bytes`]).
    #[inline]
    pub fn is_memory_device_local(&self, mem_type_idx: u32) -> bool {
        is_memory_device_local_in(&self.mem_props, mem_type_idx)
    }

    /// Whether memory type `mem_type_idx` is `HOST_COHERENT`.
    #[inline]
    pub fn is_memory_host_coherent(&self, mem_type_idx: u32) -> bool {
        let idx = mem_type_idx as usize;
        idx < (self.mem_props.memory_type_count as usize).min(vk::VK_MAX_MEMORY_TYPES)
            && (self.mem_props.memory_types[idx].property_flags
                & vk::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                != 0
    }

    /// Allocate `VkDeviceMemory` and account its size in [`Self::vram_bytes`] when the chosen
    /// memory type is `DEVICE_LOCAL`.
    pub fn alloc_memory(
        &self,
        info: &vk::VkMemoryAllocateInfo,
    ) -> Result<vk::VkDeviceMemory, String> {
        let mut mem = vk::VkDeviceMemory::NULL;
        // SAFETY: `self.device` is live and `info` is a valid `VkMemoryAllocateInfo`.
        let r = unsafe { (self.dev_fn.allocate_memory)(self.device, info, null(), &raw mut mem) };
        vk::vk_ok(r).map_err(|e| {
            format!(
                "vkAllocateMemory ({} bytes, type {}): {}",
                info.allocation_size,
                info.memory_type_index,
                vk::vk_result_name(e)
            )
        })?;
        if self.is_memory_device_local(info.memory_type_index) {
            self.vram_bytes
                .fetch_add(info.allocation_size, Ordering::Relaxed);
        }
        Ok(mem)
    }

    /// Free `VkDeviceMemory` previously allocated via [`Self::alloc_memory`], decrementing
    /// [`Self::vram_bytes`] only when `in_vram` is `true` (matching `DEVICE_LOCAL` at alloc time).
    pub fn free_memory_with_vram(
        &self,
        mem: vk::VkDeviceMemory,
        size: vk::VkDeviceSize,
        in_vram: bool,
    ) {
        if mem.is_null() {
            return;
        }
        // SAFETY: `mem` belongs to `self.device` and is no longer referenced by GPU work.
        unsafe { (self.dev_fn.free_memory)(self.device, mem, null()) };
        if !in_vram {
            return;
        }
        let mut cur = self.vram_bytes.load(Ordering::Relaxed);
        loop {
            let next = cur.saturating_sub(size);
            match self.vram_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Total `DEVICE_LOCAL` bytes currently allocated via [`Self::alloc_memory`] on this device.
    #[inline]
    pub fn vram_bytes(&self) -> u64 {
        self.vram_bytes.load(Ordering::Relaxed)
    }

    /// Whether the device can export Linux DMA-BUF fds from `VkDeviceMemory`.
    #[inline]
    pub fn supports_dmabuf_export(&self) -> bool {
        self.ext.external_memory_fd
            && self.ext.external_memory_dma_buf
            && self.dev_fn.get_memory_fd_khr.is_some()
    }

    /// Whether the device can export `OPAQUE_FD` fds from `VkDeviceMemory`
    /// (`VK_KHR_external_memory_fd`).
    #[inline]
    pub fn supports_opaque_fd_export(&self) -> bool {
        self.ext.external_memory_fd && self.dev_fn.get_memory_fd_khr.is_some()
    }

    /// Whether this Vulkan physical device's `(driver_uuid, device_uuid)` matches the
    /// OpenGL context's `GL_EXT_memory_object` UUIDs (mandatory before `OPAQUE_FD` import).
    #[inline]
    pub fn matches_gl_uuid(&self, gl_driver: &[u8; 16], gl_devices: &[[u8; 16]]) -> bool {
        self.driver.matches_gl_uuid(gl_driver, gl_devices)
    }

    /// Whether `decode_qf` and `compute_qf` are distinct queue families (requiring QFOT barriers).
    #[inline]
    pub fn needs_qf_transfer(&self) -> bool {
        self.decode_qf != self.compute_qf
    }
}

impl Drop for VkContext {
    fn drop(&mut self) {
        if self.device.is_null() && self.instance.is_null() {
            return;
        }
        let shared_compute = self
            .shared_compute
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        let handles = VkTeardownHandles {
            instance: self.instance,
            destroy_instance: self.inst_fn.destroy_instance,
            device: self.device,
            device_wait_idle: self.dev_fn.device_wait_idle,
            destroy_device: self.dev_fn.destroy_device,
            shared_compute,
            destroy_pipeline: self.dev_fn.destroy_pipeline,
            destroy_pipeline_layout: self.dev_fn.destroy_pipeline_layout,
            destroy_descriptor_set_layout: self.dev_fn.destroy_descriptor_set_layout,
            destroy_sampler: self.dev_fn.destroy_sampler,
        };
        self.device = vk::VkDevice::NULL;
        self.instance = vk::VkInstance::NULL;

        // Destroy `VkDevice` + `VkInstance` on a clean non-EGL pthread so drivers sharing
        // TLS between EGL and Vulkan never invalidate a live `EGLContext` on the caller's
        // thread, and no `std::thread` TLS destructor pins `gpu-helper.so` across `dlclose`.
        let _ = run_on_clean_thread(c"vk-ctx", move || handles.destroy());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drm_node_matching_checks_render_and_primary() {
        let mut props = vk::VkPhysicalDeviceDrmPropertiesEXT {
            has_render: vk::VK_TRUE,
            render_major: 226,
            render_minor: 128,
            has_primary: vk::VK_TRUE,
            primary_major: 226,
            primary_minor: 0,
            ..Default::default()
        };

        assert!(match_drm_node(
            &props,
            DrmNodeId {
                major: 226,
                minor: 128
            }
        ));
        assert!(match_drm_node(
            &props,
            DrmNodeId {
                major: 226,
                minor: 0
            }
        ));
        assert!(!match_drm_node(
            &props,
            DrmNodeId {
                major: 226,
                minor: 129
            }
        ));

        props.has_render = vk::VK_FALSE;
        assert!(!match_drm_node(
            &props,
            DrmNodeId {
                major: 226,
                minor: 128
            }
        ));
    }

    #[test]
    fn queue_selection_prefers_universal_compute_and_matching_codec() {
        let fams = [
            QueueFamilySummary {
                queue_flags: vk::VK_QUEUE_GRAPHICS_BIT
                    | vk::VK_QUEUE_COMPUTE_BIT
                    | vk::VK_QUEUE_TRANSFER_BIT,
                queue_count: 16,
                video_codec_ops: 0,
                query_result_status: false,
            },
            QueueFamilySummary {
                queue_flags: vk::VK_QUEUE_TRANSFER_BIT,
                queue_count: 2,
                video_codec_ops: 0,
                query_result_status: false,
            },
            QueueFamilySummary {
                queue_flags: vk::VK_QUEUE_COMPUTE_BIT | vk::VK_QUEUE_TRANSFER_BIT,
                queue_count: 8,
                video_codec_ops: 0,
                query_result_status: false,
            },
            QueueFamilySummary {
                queue_flags: vk::VK_QUEUE_VIDEO_DECODE_BIT_KHR,
                queue_count: 1,
                video_codec_ops: vk::VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR
                    | vk::VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR
                    | vk::VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR,
                query_result_status: true,
            },
        ];

        let sel = select_queue_families(&fams, vk::VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR)
            .expect("AV1 queue");
        assert_eq!(sel.decode_qf, 3);
        assert_eq!(sel.compute_qf, 0);
        assert!(sel.decode_query_result_status);

        assert!(
            select_queue_families(&fams, vk::VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR).is_none()
        );
    }

    #[test]
    fn queue_selection_prefers_unified_decode_compute_family() {
        let fams = [
            QueueFamilySummary {
                queue_flags: vk::VK_QUEUE_GRAPHICS_BIT | vk::VK_QUEUE_COMPUTE_BIT,
                queue_count: 1,
                video_codec_ops: 0,
                query_result_status: false,
            },
            QueueFamilySummary {
                queue_flags: vk::VK_QUEUE_VIDEO_DECODE_BIT_KHR | vk::VK_QUEUE_COMPUTE_BIT,
                queue_count: 1,
                video_codec_ops: vk::VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR,
                query_result_status: true,
            },
        ];
        let sel = select_queue_families(&fams, vk::VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR)
            .expect("unified queue");
        assert_eq!(sel.decode_qf, 1);
        assert_eq!(sel.compute_qf, 1);
    }

    #[test]
    fn memory_type_selection_respects_required_and_preferred_fallback() {
        let mut mp = vk::VkPhysicalDeviceMemoryProperties {
            memory_type_count: 3,
            ..Default::default()
        };
        mp.memory_types[0].property_flags = vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        mp.memory_types[1].property_flags =
            vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        mp.memory_types[2].property_flags = vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | vk::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            | vk::VK_MEMORY_PROPERTY_HOST_CACHED_BIT;

        // Prefers HOST_CACHED when available.
        assert_eq!(
            find_memory_type_in(
                &mp,
                0b111,
                vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                vk::VK_MEMORY_PROPERTY_HOST_CACHED_BIT | vk::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            ),
            Some(2)
        );
        // Falls back to non-cached HOST_VISIBLE when bit 2 is disallowed.
        assert_eq!(
            find_memory_type_in(
                &mp,
                0b011,
                vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                vk::VK_MEMORY_PROPERTY_HOST_CACHED_BIT
            ),
            Some(1)
        );
        // Session memory without DEVICE_LOCAL requirement succeeds on host-only type bits (RADV non-ReBAR).
        assert_eq!(
            find_memory_type_in(&mp, 0b010, 0, vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
            Some(1)
        );
    }

    #[test]
    fn av1_order_hints_quirk_version_boundary() {
        let mut drv = VkDriverInfo {
            driver_id: VK_DRIVER_ID_NVIDIA_PROPRIETARY,
            conformance_version: vk::VkConformanceVersion {
                major: 1,
                minor: 3,
                subminor: 8,
                patch: 2,
            },
            ..Default::default()
        };
        assert!(drv.av1_order_hints_quirk());
        drv.conformance_version.patch = 3;
        assert!(!drv.av1_order_hints_quirk());
        drv.conformance_version.patch = 0;
        drv.driver_id = VK_DRIVER_ID_MESA_RADV;
        assert!(!drv.av1_order_hints_quirk());
    }

    #[test]
    fn memory_type_avoiding_prefers_system_ram_over_rebar_and_falls_back_on_apu() {
        let mut dgpu = vk::VkPhysicalDeviceMemoryProperties {
            memory_type_count: 3,
            ..Default::default()
        };
        dgpu.memory_types[0].property_flags = vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
            | vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | vk::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        dgpu.memory_types[1].property_flags =
            vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        dgpu.memory_types[2].property_flags = vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;

        assert_eq!(
            find_memory_type_avoiding_in(
                &dgpu,
                0b111,
                vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                vk::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            ),
            Some(1)
        );
        assert_eq!(
            find_memory_type_avoiding_in(
                &dgpu,
                0b101,
                vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                vk::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            ),
            Some(2)
        );
        assert!(is_memory_device_local_in(&dgpu, 0));
        assert!(!is_memory_device_local_in(&dgpu, 1));
        assert!(!is_memory_device_local_in(&dgpu, 99));

        let mut apu = vk::VkPhysicalDeviceMemoryProperties {
            memory_type_count: 1,
            ..Default::default()
        };
        apu.memory_types[0].property_flags = vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
            | vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | vk::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        assert_eq!(
            find_memory_type_avoiding_in(
                &apu,
                0b1,
                vk::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                vk::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                vk::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            ),
            Some(0)
        );
    }

    #[test]
    fn context_pool_shares_same_node_isolates_nodes_and_evicts_after_drop() {
        let mut pool: ContextPool<Option<DrmNodeId>, u32> = ContextPool::new();
        let node_a = Some(DrmNodeId {
            major: 226,
            minor: 128,
        });
        let node_b = Some(DrmNodeId {
            major: 226,
            minor: 129,
        });

        let a1 = Arc::new(42u32);
        pool.insert(node_a, &a1);
        let a2 = pool.get(&node_a).expect("pool hit on same node");
        assert!(Arc::ptr_eq(&a1, &a2));
        assert!(pool.get(&node_b).is_none());
        assert!(pool.get(&None).is_none());

        drop(a1);
        assert!(pool.get(&node_a).is_some());
        drop(a2);
        // After the last strong Arc drops, the pool immediately reports empty (0 MiB on idle).
        assert!(pool.get(&node_a).is_none());
    }

    #[test]
    fn queue_selection_prefers_richest_decode_family_when_both_match_required() {
        let fams = [
            QueueFamilySummary {
                queue_flags: vk::VK_QUEUE_GRAPHICS_BIT | vk::VK_QUEUE_COMPUTE_BIT,
                queue_count: 1,
                video_codec_ops: 0,
                query_result_status: false,
            },
            QueueFamilySummary {
                queue_flags: vk::VK_QUEUE_VIDEO_DECODE_BIT_KHR,
                queue_count: 1,
                video_codec_ops: vk::VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR,
                query_result_status: true,
            },
            QueueFamilySummary {
                queue_flags: vk::VK_QUEUE_VIDEO_DECODE_BIT_KHR,
                queue_count: 1,
                video_codec_ops: vk::VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR
                    | vk::VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR
                    | vk::VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR,
                query_result_status: true,
            },
        ];
        let sel = select_queue_families(&fams, vk::VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR)
            .expect("richest H264 decode queue");
        assert_eq!(sel.decode_qf, 2);
        assert_eq!(sel.compute_qf, 0);
        assert_eq!(
            union_decode_codec_ops(&fams),
            vk::VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR
                | vk::VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR
                | vk::VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR
        );
    }

    #[test]
    fn union_decode_codec_ops_merges_split_decode_queue_families() {
        let fams = [
            QueueFamilySummary {
                queue_flags: vk::VK_QUEUE_VIDEO_DECODE_BIT_KHR,
                queue_count: 1,
                video_codec_ops: vk::VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR
                    | vk::VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR,
                query_result_status: true,
            },
            QueueFamilySummary {
                queue_flags: vk::VK_QUEUE_VIDEO_DECODE_BIT_KHR,
                queue_count: 1,
                video_codec_ops: vk::VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR,
                query_result_status: true,
            },
            QueueFamilySummary {
                queue_flags: vk::VK_QUEUE_VIDEO_DECODE_BIT_KHR,
                queue_count: 0,
                video_codec_ops: vk::VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR,
                query_result_status: false,
            },
        ];
        assert_eq!(
            union_decode_codec_ops(&fams),
            vk::VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR
                | vk::VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR
                | vk::VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR
        );
    }

    #[test]
    fn queue_selection_prefers_dedicated_compute_on_nvidia_and_universal_on_mesa() {
        let fams = [
            QueueFamilySummary {
                queue_flags: vk::VK_QUEUE_GRAPHICS_BIT
                    | vk::VK_QUEUE_COMPUTE_BIT
                    | vk::VK_QUEUE_TRANSFER_BIT,
                queue_count: 16,
                video_codec_ops: 0,
                query_result_status: false,
            },
            QueueFamilySummary {
                queue_flags: vk::VK_QUEUE_TRANSFER_BIT,
                queue_count: 2,
                video_codec_ops: 0,
                query_result_status: false,
            },
            QueueFamilySummary {
                queue_flags: vk::VK_QUEUE_COMPUTE_BIT | vk::VK_QUEUE_TRANSFER_BIT,
                queue_count: 8,
                video_codec_ops: 0,
                query_result_status: false,
            },
            QueueFamilySummary {
                queue_flags: vk::VK_QUEUE_VIDEO_DECODE_BIT_KHR,
                queue_count: 1,
                video_codec_ops: vk::VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR,
                query_result_status: true,
            },
        ];

        // NVIDIA proprietary prefers dedicated COMPUTE|TRANSFER (QF 2) to skip 3D GRCTX VRAM.
        let nv = select_queue_families_for_driver(
            &fams,
            vk::VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR,
            VK_DRIVER_ID_NVIDIA_PROPRIETARY,
        )
        .expect("NVIDIA queue");
        assert_eq!(nv.decode_qf, 3);
        assert_eq!(nv.compute_qf, 2);
        assert!(!nv.decode_supports_transfer);
        assert!(!nv.decode_supports_shader_read_layout);

        // RTX 5070-style QF 3 with VK_QUEUE_TRANSFER_BIT unlocks direct decode-queue NV12 copy.
        let mut rtx_fams = fams;
        rtx_fams[3].queue_flags |= vk::VK_QUEUE_TRANSFER_BIT;
        let rtx = select_queue_families_for_driver(
            &rtx_fams,
            vk::VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR,
            VK_DRIVER_ID_NVIDIA_PROPRIETARY,
        )
        .expect("RTX queue");
        assert_eq!(rtx.decode_qf, 3);
        assert_eq!(rtx.compute_qf, 2);
        assert!(rtx.decode_supports_transfer);
        assert!(!rtx.decode_supports_shader_read_layout);

        // RADV and ANV keep universal GRAPHICS|COMPUTE (QF 0).
        for drv in [VK_DRIVER_ID_MESA_RADV, VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA] {
            let mesa = select_queue_families_for_driver(
                &fams,
                vk::VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR,
                drv,
            )
            .expect("Mesa queue");
            assert_eq!(mesa.decode_qf, 3);
            assert_eq!(mesa.compute_qf, 0);
        }

        // NVIDIA falls back cleanly to universal GRAPHICS|COMPUTE if no dedicated compute exists.
        let no_ded = [fams[0], fams[3]];
        let nv_fb = select_queue_families_for_driver(
            &no_ded,
            vk::VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR,
            VK_DRIVER_ID_NVIDIA_PROPRIETARY,
        )
        .expect("NVIDIA fallback queue");
        assert_eq!(nv_fb.compute_qf, 0);
    }

    #[test]
    fn clean_pthread_helper_returns_value_and_contains_panics() {
        let val = run_on_clean_thread(c"vk-test", || 1234u32).expect("thread ok");
        assert_eq!(val, 1234);

        let panicked = run_on_clean_thread(c"vk-test", || -> u32 { panic!("boom") });
        assert!(panicked.is_err());
    }

    #[test]
    fn driver_uuid_matching_requires_nonzero_driver_and_device_match() {
        let drv = [0x11u8; 16];
        let dev_a = [0xAAu8; 16];
        let dev_b = [0xBBu8; 16];
        let info = VkDriverInfo {
            driver_uuid: drv,
            device_uuid: dev_a,
            ..Default::default()
        };
        assert!(info.matches_gl_uuid(&drv, &[dev_b, dev_a]));
        assert!(!info.matches_gl_uuid(&drv, &[dev_b]));
        assert!(!info.matches_gl_uuid(&[0x22u8; 16], &[dev_a]));
        assert!(!info.matches_gl_uuid(&drv, &[]));

        let zero = VkDriverInfo::default();
        assert!(!zero.matches_gl_uuid(&[0u8; 16], &[[0u8; 16]]));
    }
}
