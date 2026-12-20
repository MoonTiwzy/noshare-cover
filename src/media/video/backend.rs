//! Picks the demuxer and decoder for a file and settings.
//!
//! Priority order (locality-first, strict zero-CUDA invariant):
//! - `backend = auto`:
//!   - On an NVIDIA compositor GPU (`shared && nvidia`) with `cpu_nv12 == true` and no
//!     explicit `gpu_device`: small covers (`coded_pixels <= 1280 * 720`, including portrait
//!     `720x1280`) and 1-frame covers prefer CPU NV12 first (avoids Vulkan VRAM/clock
//!     overhead) while keeping Vulkan Video as spare; heavy covers (`> 1280 * 720`) keep
//!     Vulkan Video first with CPU cascade as spare.
//!   - Otherwise:
//!     1. Compositor GPU (`shared == true`): Vulkan Video (non-VP8) -> VA-API (non-NVIDIA).
//!     2. Awake secondary GPUs (`!suspended`, or explicitly pinned `gpu_device`):
//!        Vulkan Video (non-VP8) -> VA-API (non-NVIDIA). Never wakes a D3cold laptop dGPU.
//!     3. Ordered software CPU cascade (`libavcodec`, `libdav1d`, `libvpx`, `libopenh264`).
//!        Never loads `libcuda` / NVDEC or NVIDIA VA-API in `auto` mode.
//! - `backend = gpu`:
//!   1. Compositor GPU: Vulkan Video (non-VP8) -> VA-API (non-NVIDIA).
//!   2. Secondary GPUs: Vulkan Video (non-VP8) -> VA-API (non-NVIDIA).
//!      Never falls back to CPU and never loads CUDA/NVDEC.
//! - `backend = cpu`: ordered software CPU cascade only (never touches `/dev/dri`).
//! - `backend = vulkan` / `vaapi` / `nvdec`: explicit opt-in to that backend only.
//!
//! When an earlier decoder opens for the codec and rejects the stream at the first
//! packets (for example H.264 High 10 / 4:2:2 / 4:4:4 or HEVC 4:2:2), `Pipeline` drops
//! the failed decoder first (releasing its VRAM) and cascades through every remaining
//! candidate automatically before the first frame.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::pipeline::{Codec, Decoder, Demuxer, Pipeline, Spare, VideoInfo};
use crate::config::{Backend, GlUuids, Settings};
use crate::gpu;

/// Maximum coded pixel area (`1280 * 720`, covering both landscape and portrait 720p)
/// where smart `auto` on an NVIDIA compositor GPU prefers CPU NV12 ahead of Vulkan Video.
const SMALL_NVIDIA_MAX_PIXELS: u64 = 1280 * 720;

#[derive(Debug, Clone, PartialEq, Eq)]
struct NodeInfo {
    path: PathBuf,
    shared: bool,
    nvidia: bool,
    suspended: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CpuBackend {
    Ffmpeg,
    Dav1d,
    Vpx,
    OpenH264,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Candidate {
    Vulkan { node: PathBuf, shared: bool },
    Vaapi { node: PathBuf, shared: bool },
    Cpu(CpuBackend),
    Nvdec { node: PathBuf },
}

impl Candidate {
    fn label(&self) -> &'static str {
        match self {
            Self::Vulkan { .. } => "GPU Vulkan",
            Self::Vaapi { .. } => "GPU VA-API",
            Self::Cpu(CpuBackend::Ffmpeg) => "CPU FFmpeg",
            Self::Cpu(CpuBackend::Dav1d) => "CPU dav1d",
            Self::Cpu(CpuBackend::Vpx) => "CPU libvpx",
            Self::Cpu(CpuBackend::OpenH264) => "CPU openh264",
            Self::Nvdec { .. } => "GPU NVDEC",
        }
    }

    fn open(
        &self,
        info: &VideoInfo,
        nv12_mods: &[u64],
        gl_uuids: Option<&GlUuids>,
        cpu_nv12: bool,
    ) -> Result<Box<dyn Decoder>, String> {
        let mut dec = match self {
            Self::Vulkan { node, shared } => open_vulkan(info, node, *shared, nv12_mods, gl_uuids)?,
            Self::Vaapi { node, shared } => open_vaapi(&info.codec, node, *shared)?,
            Self::Cpu(cpu) => open_sw(*cpu, info)?,
            Self::Nvdec { node } => open_nvdec(&info.codec, node)?,
        };
        dec.set_output_nv12(cpu_nv12);
        Ok(dec)
    }
}

/// Ordered per-codec CPU decoder cascade:
/// - H.264: FFmpeg (`h264`, all profiles incl. High 10 / 4:2:2 / 4:4:4) -> OpenH264
/// - HEVC: FFmpeg (`hevc`, 8/10-bit)
/// - AV1: libdav1d (already mapped in Hyprland, zero extra RSS) -> FFmpeg
/// - VP8/VP9: libvpx (lightweight, 8/10/12-bit/RGB) -> FFmpeg
fn cpu_candidates(codec: &Codec) -> Vec<Candidate> {
    match codec {
        Codec::H264 => vec![
            Candidate::Cpu(CpuBackend::Ffmpeg),
            Candidate::Cpu(CpuBackend::OpenH264),
        ],
        Codec::Hevc => vec![Candidate::Cpu(CpuBackend::Ffmpeg)],
        Codec::Av1 => vec![
            Candidate::Cpu(CpuBackend::Dav1d),
            Candidate::Cpu(CpuBackend::Ffmpeg),
        ],
        Codec::Vp8 | Codec::Vp9 => vec![
            Candidate::Cpu(CpuBackend::Vpx),
            Candidate::Cpu(CpuBackend::Ffmpeg),
        ],
        Codec::Other(_) => vec![Candidate::Cpu(CpuBackend::Ffmpeg)],
    }
}

fn push_zero_cuda_gpu_node(plan: &mut Vec<Candidate>, codec: &Codec, n: &NodeInfo) {
    // Vulkan Video has no VP8 decode extension.
    if !matches!(codec, Codec::Vp8 | Codec::Other(_)) {
        plan.push(Candidate::Vulkan {
            node: n.path.clone(),
            shared: n.shared,
        });
    }
    // VA-API on non-NVIDIA GPUs only (avoids nvidia-vaapi-driver pulling libcuda).
    if !matches!(codec, Codec::Other(_)) && !n.nvidia {
        plan.push(Candidate::Vaapi {
            node: n.path.clone(),
            shared: n.shared,
        });
    }
}

/// Pure priority planner, separated from device I/O so every vendor/backend/codec matrix
/// can be unit-tested without opening any GPU node.
fn plan_candidates(
    info: &VideoInfo,
    single_frame: bool,
    backend: Backend,
    nodes: &[NodeInfo],
    explicit_device: bool,
    cpu_nv12: bool,
) -> Vec<Candidate> {
    let codec = &info.codec;
    match backend {
        Backend::Cpu => cpu_candidates(codec),
        Backend::Auto => {
            let coded_pixels = u64::from(info.width) * u64::from(info.height);
            let nvidia_compositor = nodes.iter().any(|n| n.shared && n.nvidia);
            let prefer_cpu_nv12 = nvidia_compositor
                && cpu_nv12
                && !explicit_device
                && (single_frame || (coded_pixels > 0 && coded_pixels <= SMALL_NVIDIA_MAX_PIXELS));

            let mut plan = Vec::new();
            if prefer_cpu_nv12 {
                // On NVIDIA with direct GLES3 NV12 upload, <= 720p and 1-frame covers avoid
                // Vulkan Video VRAM/clock overhead while keeping GPU decoders as spares.
                plan.extend(cpu_candidates(codec));
            }
            // 1. Compositor GPU first (zero-copy DMA-BUF / OPAQUE_FD, already awake).
            for n in nodes.iter().filter(|n| n.shared) {
                push_zero_cuda_gpu_node(&mut plan, codec, n);
            }
            // 2. Awake secondary GPUs (never wake a D3cold laptop dGPU unless explicitly pinned).
            for n in nodes
                .iter()
                .filter(|n| !n.shared && (!n.suspended || explicit_device))
            {
                push_zero_cuda_gpu_node(&mut plan, codec, n);
            }
            if !prefer_cpu_nv12 {
                // 3. Ordered software CPU cascade (zero CUDA/NVDEC).
                plan.extend(cpu_candidates(codec));
            }
            plan
        }
        Backend::Gpu => {
            let mut plan = Vec::new();
            // Locality-first zero-CUDA GPU decoding: never CPU, never NVDEC/CUDA.
            for n in nodes.iter().filter(|n| n.shared) {
                push_zero_cuda_gpu_node(&mut plan, codec, n);
            }
            for n in nodes.iter().filter(|n| !n.shared) {
                push_zero_cuda_gpu_node(&mut plan, codec, n);
            }
            plan
        }
        Backend::Vulkan => {
            if matches!(codec, Codec::Vp8 | Codec::Other(_)) {
                return Vec::new();
            }
            nodes
                .iter()
                .map(|n| Candidate::Vulkan {
                    node: n.path.clone(),
                    shared: n.shared,
                })
                .collect()
        }
        Backend::Vaapi => {
            if matches!(codec, Codec::Other(_)) {
                return Vec::new();
            }
            // Explicit opt-in allows NVIDIA VA-API testing too.
            nodes
                .iter()
                .map(|n| Candidate::Vaapi {
                    node: n.path.clone(),
                    shared: n.shared,
                })
                .collect()
        }
        Backend::Nvdec => {
            if matches!(codec, Codec::Other(_)) {
                return Vec::new();
            }
            nodes
                .iter()
                .filter(|n| n.nvidia)
                .map(|n| Candidate::Nvdec {
                    node: n.path.clone(),
                })
                .collect()
        }
    }
}

pub fn open_pipeline(path: &Path, looped: bool, settings: &Settings) -> Result<Pipeline, String> {
    let demux = open_demuxer(path)?;
    let single_frame = demux.is_single_frame();
    let (decoder, spares, attempts) =
        open_decoder_with_spares(demux.info(), single_frame, settings)?;
    Ok(Pipeline::new(demux, decoder, looped)
        .with_cpu_nv12(settings.cpu_nv12)
        .with_attempts(attempts)
        .with_spares(spares))
}

fn open_demuxer(path: &Path) -> Result<Box<dyn Demuxer>, String> {
    super::demux::open(path)
}

/// Software decoder thread cap tuned by codec and coded area:
/// - `<= 1920x1080`: `1` thread for all codecs (no frame-thread latency or extra DPB RSS)
/// - `<= 2560x1440`: `1` for H.264/VP8, `2` for HEVC/VP9/AV1
/// - `<= 5_000_000` px (`2560x1920`): `1` for H.264 (decodes >120 fps on 1 thread while
///   saving ~25 MiB RSS and 2 worker threads vs frame-threading)
/// - `> 2560x1440` (4K+): `3` for `libdav1d`, `2` for FFmpeg / libvpx
#[cfg_attr(
    not(any(feature = "cpu-ffmpeg", feature = "cpu-av1", feature = "cpu-vpx", test)),
    allow(dead_code)
)]
fn sw_thread_cap(which: CpuBackend, codec: &Codec, width: u32, height: u32) -> usize {
    let pixels = u64::from(width) * u64::from(height);
    if pixels == 0 {
        match codec {
            Codec::H264 | Codec::Vp8 => 1,
            Codec::Hevc | Codec::Vp9 | Codec::Av1 | Codec::Other(_) => 2,
        }
    } else if pixels <= 1920 * 1080 {
        1
    } else if pixels <= 2560 * 1440 {
        match codec {
            Codec::H264 | Codec::Vp8 => 1,
            Codec::Hevc | Codec::Vp9 | Codec::Av1 | Codec::Other(_) => 2,
        }
    } else if matches!(codec, Codec::H264) && pixels <= 5_000_000 {
        1
    } else if which == CpuBackend::Dav1d {
        3
    } else {
        2
    }
}

/// Software decoder thread count scaled by codec and frame area so covers don't
/// allocate redundant frame-threading worker pools or DPB buffers.
#[cfg_attr(
    not(any(feature = "cpu-ffmpeg", feature = "cpu-av1", feature = "cpu-vpx", test)),
    allow(dead_code)
)]
fn sw_threads(which: CpuBackend, codec: &Codec, width: u32, height: u32) -> usize {
    let max = sw_thread_cap(which, codec, width, height);
    std::thread::available_parallelism().map_or(max.min(2), |n| n.get().clamp(1, max))
}

type OpenedDecoder = (Box<dyn Decoder>, Vec<Spare>, Vec<String>);

fn open_decoder_with_spares(
    info: &VideoInfo,
    single_frame: bool,
    settings: &Settings,
) -> Result<OpenedDecoder, String> {
    let mut reasons = Vec::new();
    let mut nodes = Vec::new();

    if settings.backend != Backend::Cpu {
        let compositor = settings.compositor.as_deref();
        match gpu::render_node_order(settings.gpu_device.as_deref(), compositor) {
            Ok(ordered) => {
                for path in ordered {
                    // Decoded on the compositor's own GPU, frames stay in video memory.
                    let shared =
                        compositor.is_some() && gpu::device_of_node(&path).as_deref() == compositor;
                    let nvidia = gpu::node_is_nvidia(&path);
                    let suspended = !shared && gpu::node_is_suspended(&path);
                    nodes.push(NodeInfo {
                        path,
                        shared,
                        nvidia,
                        suspended,
                    });
                }
            }
            Err(e) => reasons.push(format!("GPU: {e}")),
        }
    }

    let plan = plan_candidates(
        info,
        single_frame,
        settings.backend,
        &nodes,
        settings.gpu_device.is_some(),
        settings.cpu_nv12,
    );
    let nv12_mods: Arc<[u64]> = Arc::from(settings.nv12_mods.as_slice());
    let gl_uuids: Option<Arc<GlUuids>> = settings.gl_uuids.clone().map(Arc::new);
    let cpu_nv12 = settings.cpu_nv12;

    let mut iter = plan.into_iter();
    while let Some(cand) = iter.next() {
        match cand.open(info, &nv12_mods, gl_uuids.as_deref(), cpu_nv12) {
            Ok(decoder) => {
                let spares = iter
                    .map(|next| {
                        let label = next.label();
                        let mods = Arc::clone(&nv12_mods);
                        let uuids = gl_uuids.clone();
                        Spare::new(label, move |vi| {
                            next.open(vi, &mods, uuids.as_deref(), cpu_nv12)
                        })
                    })
                    .collect();
                return Ok((decoder, spares, reasons));
            }
            Err(e) => reasons.push(format!("{}: {e}", cand.label())),
        }
    }

    if reasons.is_empty() {
        match settings.backend {
            Backend::Gpu => reasons.push(format!(
                "GPU: no zero-CUDA hardware decoder supports {:?} (use backend = \"auto\" for CPU fallback, or backend = \"nvdec\" to opt into CUDA VRAM)",
                info.codec
            )),
            Backend::Vulkan => reasons.push(format!(
                "GPU Vulkan: Vulkan Video does not support {:?}",
                info.codec
            )),
            Backend::Vaapi => reasons.push(format!(
                "GPU VA-API: no VA-API decoder supports {:?}",
                info.codec
            )),
            Backend::Nvdec => {
                #[cfg(feature = "nvdec")]
                reasons.push(format!(
                    "GPU NVDEC: no NVIDIA GPU available for {:?}",
                    info.codec
                ));
                #[cfg(not(feature = "nvdec"))]
                reasons.push(format!(
                    "GPU NVDEC: disabled in this build for {:?} (use backend = \"auto\" or \"vulkan\", or rebuild with NSC_NVDEC=1)",
                    info.codec
                ));
            }
            Backend::Auto | Backend::Cpu => reasons.push(format!(
                "CPU: no decoder supports {:?}",
                info.codec
            )),
        }
    }
    Err(reasons.join("; "))
}

#[cfg_attr(
    not(all(feature = "vulkan", target_os = "linux")),
    allow(unused_variables)
)]
fn open_vulkan(
    info: &VideoInfo,
    node: &Path,
    shared: bool,
    nv12_mods: &[u64],
    gl_uuids: Option<&GlUuids>,
) -> Result<Box<dyn Decoder>, String> {
    #[cfg(all(feature = "vulkan", target_os = "linux"))]
    {
        Ok(Box::new(super::decode::vulkan::VulkanDecoder::new(
            &info.codec,
            node,
            info.width,
            info.height,
            shared,
            nv12_mods,
            gl_uuids,
        )?))
    }
    #[cfg(not(all(feature = "vulkan", target_os = "linux")))]
    {
        Err(format!(
            "Vulkan Video is not available in this build ({:?}, {})",
            info.codec,
            node.display()
        ))
    }
}

#[cfg_attr(
    not(all(feature = "vaapi", target_os = "linux")),
    allow(unused_variables)
)]
fn open_vaapi(codec: &Codec, node: &Path, shared: bool) -> Result<Box<dyn Decoder>, String> {
    #[cfg(all(feature = "vaapi", target_os = "linux"))]
    {
        Ok(Box::new(super::decode::vaapi::VaapiDecoder::new(
            codec, node, shared,
        )?))
    }
    #[cfg(not(all(feature = "vaapi", target_os = "linux")))]
    {
        Err(format!(
            "VA-API is not available in this build ({codec:?}, {})",
            node.display()
        ))
    }
}

#[cfg_attr(not(feature = "nvdec"), allow(unused_variables))]
fn open_nvdec(codec: &Codec, node: &Path) -> Result<Box<dyn Decoder>, String> {
    #[cfg(feature = "nvdec")]
    {
        Ok(Box::new(super::decode::nvdec::NvdecDecoder::new(
            codec,
            Some(node),
        )?))
    }
    #[cfg(not(feature = "nvdec"))]
    {
        Err(format!(
            "NVDEC is disabled in this build ({codec:?}, {}); use backend = \"auto\" or \"vulkan\" (zero CUDA), or rebuild with NSC_NVDEC=1",
            node.display()
        ))
    }
}

fn open_sw(which: CpuBackend, info: &VideoInfo) -> Result<Box<dyn Decoder>, String> {
    #[cfg(any(feature = "cpu-ffmpeg", feature = "cpu-av1", feature = "cpu-vpx"))]
    let threads = sw_threads(which, &info.codec, info.width, info.height);
    match which {
        CpuBackend::Ffmpeg => {
            #[cfg(feature = "cpu-ffmpeg")]
            {
                Ok(Box::new(
                    super::decode::ffmpeg::FfmpegDecoder::with_threads(&info.codec, threads)?,
                ))
            }
            #[cfg(not(feature = "cpu-ffmpeg"))]
            {
                Err(format!(
                    "FFmpeg CPU decoder is not enabled in this build ({:?})",
                    info.codec
                ))
            }
        }
        CpuBackend::Dav1d => {
            #[cfg(feature = "cpu-av1")]
            {
                Ok(Box::new(super::decode::av1::Av1Decoder::with_threads(
                    threads,
                )?))
            }
            #[cfg(not(feature = "cpu-av1"))]
            {
                Err("libdav1d CPU decoder is not enabled in this build".into())
            }
        }
        CpuBackend::Vpx => {
            #[cfg(feature = "cpu-vpx")]
            {
                Ok(Box::new(super::decode::vpx::VpxDecoder::with_threads(
                    &info.codec,
                    threads,
                )?))
            }
            #[cfg(not(feature = "cpu-vpx"))]
            {
                Err(format!(
                    "libvpx CPU decoder is not enabled in this build ({:?})",
                    info.codec
                ))
            }
        }
        CpuBackend::OpenH264 => {
            #[cfg(feature = "cpu-h264")]
            {
                Ok(Box::new(super::decode::h264::H264Decoder::new()?))
            }
            #[cfg(not(feature = "cpu-h264"))]
            {
                Err("openh264 CPU decoder is not enabled in this build".into())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info_wh(codec: Codec, width: u32, height: u32) -> VideoInfo {
        VideoInfo {
            width,
            height,
            duration: None,
            codec,
        }
    }

    fn info(codec: Codec) -> VideoInfo {
        info_wh(codec, 1920, 1080)
    }

    fn hybrid_nodes() -> Vec<NodeInfo> {
        vec![
            NodeInfo {
                path: PathBuf::from("/dev/dri/renderD128"),
                shared: true,
                nvidia: true,
                suspended: false,
            },
            NodeInfo {
                path: PathBuf::from("/dev/dri/renderD129"),
                shared: false,
                nvidia: false,
                suspended: false,
            },
        ]
    }

    fn laptop_igpu_plus_suspended_dgpu() -> Vec<NodeInfo> {
        vec![
            NodeInfo {
                path: PathBuf::from("/dev/dri/renderD128"),
                shared: true,
                nvidia: false,
                suspended: false,
            },
            NodeInfo {
                path: PathBuf::from("/dev/dri/renderD129"),
                shared: false,
                nvidia: true,
                suspended: true,
            },
        ]
    }

    #[test]
    fn gpu_only_reports_why() {
        let s = Settings {
            backend: Backend::Gpu,
            gpu_device: Some("/nonexistent/renderD999".into()),
            ..Settings::default()
        };
        let err = open_decoder_with_spares(&info(Codec::Av1), false, &s)
            .err()
            .unwrap();
        assert!(err.contains("GPU"), "{err}");
        assert!(!err.contains("CPU"), "gpu-only must not fall back: {err}");
    }

    #[test]
    fn auto_tries_both() {
        let s = Settings {
            backend: Backend::Auto,
            gpu_device: Some("/nonexistent/renderD999".into()),
            ..Settings::default()
        };
        let err = open_decoder_with_spares(&info(Codec::Other("V_TEST".into())), false, &s)
            .err()
            .unwrap();
        assert!(err.contains("GPU") && err.contains("CPU"), "{err}");
    }

    #[test]
    fn auto_is_locality_first_and_never_triggers_cuda() {
        let nodes = hybrid_nodes();
        let h264 = plan_candidates(
            &info(Codec::H264),
            false,
            Backend::Auto,
            &nodes,
            false,
            true,
        );
        assert_eq!(
            h264,
            vec![
                Candidate::Vulkan {
                    node: PathBuf::from("/dev/dri/renderD128"),
                    shared: true,
                },
                Candidate::Vulkan {
                    node: PathBuf::from("/dev/dri/renderD129"),
                    shared: false,
                },
                Candidate::Vaapi {
                    node: PathBuf::from("/dev/dri/renderD129"),
                    shared: false,
                },
                Candidate::Cpu(CpuBackend::Ffmpeg),
                Candidate::Cpu(CpuBackend::OpenH264),
            ]
        );

        // VP8 skips Vulkan Video, tries non-NVIDIA VA-API then libvpx -> FFmpeg (never CUDA).
        let vp8 = plan_candidates(&info(Codec::Vp8), false, Backend::Auto, &nodes, false, true);
        assert_eq!(
            vp8,
            vec![
                Candidate::Vaapi {
                    node: PathBuf::from("/dev/dri/renderD129"),
                    shared: false,
                },
                Candidate::Cpu(CpuBackend::Vpx),
                Candidate::Cpu(CpuBackend::Ffmpeg),
            ]
        );

        // HEVC uses CPU FFmpeg and NEVER pulls NVDEC/CUDA even with explicit_device.
        for explicit in [false, true] {
            let hevc = plan_candidates(
                &info(Codec::Hevc),
                false,
                Backend::Auto,
                &nodes,
                explicit,
                true,
            );
            assert!(
                !hevc.iter().any(|c| matches!(c, Candidate::Nvdec { .. })),
                "auto must never pull CUDA: {hevc:?}"
            );
            assert_eq!(hevc.last(), Some(&Candidate::Cpu(CpuBackend::Ffmpeg)));
        }

        // Hybrid laptop with iGPU compositor + D3cold NVIDIA dGPU: tries iGPU Vulkan -> iGPU VA-API
        // -> CPU without ever waking the suspended NVIDIA dGPU!
        let laptop = laptop_igpu_plus_suspended_dgpu();
        let laptop_h264 = plan_candidates(
            &info_wh(Codec::H264, 720, 540),
            false,
            Backend::Auto,
            &laptop,
            false,
            true,
        );
        assert_eq!(
            laptop_h264,
            vec![
                Candidate::Vulkan {
                    node: PathBuf::from("/dev/dri/renderD128"),
                    shared: true,
                },
                Candidate::Vaapi {
                    node: PathBuf::from("/dev/dri/renderD128"),
                    shared: true,
                },
                Candidate::Cpu(CpuBackend::Ffmpeg),
                Candidate::Cpu(CpuBackend::OpenH264),
            ]
        );
    }

    #[test]
    fn auto_smart_nvidia_policy_prefers_cpu_nv12_for_small_and_single_frame_covers() {
        let nodes = hybrid_nodes();

        // <= 720p (landscape 1280x720, portrait 720x1280, small 720x540) on NVIDIA with
        // cpu_nv12=true puts CPU NV12 first and keeps Vulkan Video as spare.
        for (w, h) in [(720, 540), (720, 1280), (1280, 720)] {
            let plan = plan_candidates(
                &info_wh(Codec::H264, w, h),
                false,
                Backend::Auto,
                &nodes,
                false,
                true,
            );
            assert_eq!(
                plan,
                vec![
                    Candidate::Cpu(CpuBackend::Ffmpeg),
                    Candidate::Cpu(CpuBackend::OpenH264),
                    Candidate::Vulkan {
                        node: PathBuf::from("/dev/dri/renderD128"),
                        shared: true,
                    },
                    Candidate::Vulkan {
                        node: PathBuf::from("/dev/dri/renderD129"),
                        shared: false,
                    },
                    Candidate::Vaapi {
                        node: PathBuf::from("/dev/dri/renderD129"),
                        shared: false,
                    },
                ],
                "{w}x{h} should prefer CPU NV12 first on NVIDIA"
            );
        }

        // Single-frame 4K cover on NVIDIA also prefers CPU NV12 first (avoids Vulkan init).
        let still_4k = plan_candidates(
            &info_wh(Codec::Hevc, 3840, 2160),
            true,
            Backend::Auto,
            &nodes,
            false,
            true,
        );
        assert_eq!(still_4k[0], Candidate::Cpu(CpuBackend::Ffmpeg));
        assert_eq!(
            still_4k[1],
            Candidate::Vulkan {
                node: PathBuf::from("/dev/dri/renderD128"),
                shared: true,
            }
        );

        // Heavy covers (> 720p: 1080p, 1440p, 2560x1920, 4K) stay Vulkan-first.
        for (w, h) in [(1920, 1080), (2560, 1440), (2560, 1920), (3840, 2160)] {
            let plan = plan_candidates(
                &info_wh(Codec::H264, w, h),
                false,
                Backend::Auto,
                &nodes,
                false,
                true,
            );
            assert_eq!(
                plan[0],
                Candidate::Vulkan {
                    node: PathBuf::from("/dev/dri/renderD128"),
                    shared: true,
                },
                "{w}x{h} must stay Vulkan-first"
            );
        }

        // Without cpu_nv12, with an explicit gpu_device, or on explicit Vulkan/GPU backend,
        // even <= 720p stays GPU-first.
        let no_nv12 = plan_candidates(
            &info_wh(Codec::H264, 720, 540),
            false,
            Backend::Auto,
            &nodes,
            false,
            false,
        );
        assert!(matches!(no_nv12[0], Candidate::Vulkan { shared: true, .. }));

        let pinned = plan_candidates(
            &info_wh(Codec::H264, 720, 540),
            false,
            Backend::Auto,
            &nodes,
            true,
            true,
        );
        assert!(matches!(pinned[0], Candidate::Vulkan { shared: true, .. }));

        let explicit_vk = plan_candidates(
            &info_wh(Codec::H264, 720, 540),
            true,
            Backend::Vulkan,
            &nodes,
            false,
            true,
        );
        assert!(!explicit_vk.iter().any(|c| matches!(c, Candidate::Cpu(_))));
    }

    #[test]
    fn gpu_mode_is_zero_cuda_and_never_cpu() {
        let nodes = hybrid_nodes();
        let gpu = plan_candidates(&info(Codec::Av1), false, Backend::Gpu, &nodes, false, true);
        assert_eq!(
            gpu,
            vec![
                Candidate::Vulkan {
                    node: PathBuf::from("/dev/dri/renderD128"),
                    shared: true,
                },
                Candidate::Vulkan {
                    node: PathBuf::from("/dev/dri/renderD129"),
                    shared: false,
                },
                Candidate::Vaapi {
                    node: PathBuf::from("/dev/dri/renderD129"),
                    shared: false,
                },
            ]
        );
        assert!(!gpu.iter().any(|c| matches!(c, Candidate::Cpu(_))));
        assert!(!gpu.iter().any(|c| matches!(c, Candidate::Nvdec { .. })));
    }

    #[test]
    fn explicit_vulkan_vaapi_nvdec_backends_are_strict_opt_in() {
        let nodes = hybrid_nodes();
        assert_eq!(
            plan_candidates(
                &info(Codec::H264),
                false,
                Backend::Vulkan,
                &nodes,
                false,
                true,
            ),
            vec![
                Candidate::Vulkan {
                    node: PathBuf::from("/dev/dri/renderD128"),
                    shared: true,
                },
                Candidate::Vulkan {
                    node: PathBuf::from("/dev/dri/renderD129"),
                    shared: false,
                },
            ]
        );
        assert!(
            plan_candidates(
                &info(Codec::Vp8),
                false,
                Backend::Vulkan,
                &nodes,
                false,
                true,
            )
            .is_empty()
        );

        // Explicit VA-API allows NVIDIA VA-API too.
        assert_eq!(
            plan_candidates(
                &info(Codec::H264),
                false,
                Backend::Vaapi,
                &nodes,
                false,
                true,
            ),
            vec![
                Candidate::Vaapi {
                    node: PathBuf::from("/dev/dri/renderD128"),
                    shared: true,
                },
                Candidate::Vaapi {
                    node: PathBuf::from("/dev/dri/renderD129"),
                    shared: false,
                },
            ]
        );

        // Explicit NVDEC is the ONLY path that selects CUDA/NVDEC.
        assert_eq!(
            plan_candidates(
                &info(Codec::Hevc),
                false,
                Backend::Nvdec,
                &nodes,
                false,
                true,
            ),
            vec![Candidate::Nvdec {
                node: PathBuf::from("/dev/dri/renderD128"),
            }]
        );
    }

    #[test]
    fn cpu_mode_plans_ordered_per_codec_spares() {
        let nodes = hybrid_nodes();
        assert_eq!(
            plan_candidates(&info(Codec::H264), false, Backend::Cpu, &nodes, false, true),
            vec![
                Candidate::Cpu(CpuBackend::Ffmpeg),
                Candidate::Cpu(CpuBackend::OpenH264),
            ]
        );
        assert_eq!(
            plan_candidates(&info(Codec::Hevc), false, Backend::Cpu, &nodes, false, true),
            vec![Candidate::Cpu(CpuBackend::Ffmpeg)]
        );
        assert_eq!(
            plan_candidates(&info(Codec::Av1), false, Backend::Cpu, &nodes, false, true),
            vec![
                Candidate::Cpu(CpuBackend::Dav1d),
                Candidate::Cpu(CpuBackend::Ffmpeg),
            ]
        );
        assert_eq!(
            plan_candidates(&info(Codec::Vp9), false, Backend::Cpu, &nodes, false, true),
            vec![
                Candidate::Cpu(CpuBackend::Vpx),
                Candidate::Cpu(CpuBackend::Ffmpeg),
            ]
        );
    }

    #[test]
    fn sw_threads_scales_with_codec_and_resolution() {
        // <= 1080p: 1 thread for all codecs (0 frame-thread latency / DPB overhead).
        for (which, codec) in [
            (CpuBackend::Ffmpeg, Codec::H264),
            (CpuBackend::Ffmpeg, Codec::Hevc),
            (CpuBackend::Vpx, Codec::Vp8),
            (CpuBackend::Vpx, Codec::Vp9),
            (CpuBackend::Dav1d, Codec::Av1),
        ] {
            assert_eq!(sw_thread_cap(which, &codec, 1280, 720), 1);
            assert_eq!(sw_thread_cap(which, &codec, 1920, 1080), 1);
            assert_eq!(sw_threads(which, &codec, 1920, 1080), 1);
        }

        // 1440p: 1 for H.264/VP8, 2 for HEVC/VP9/AV1.
        assert_eq!(
            sw_thread_cap(CpuBackend::Ffmpeg, &Codec::H264, 2560, 1440),
            1
        );
        assert_eq!(
            sw_thread_cap(CpuBackend::Ffmpeg, &Codec::H264, 2560, 1920),
            1
        );
        assert_eq!(sw_thread_cap(CpuBackend::Vpx, &Codec::Vp8, 2560, 1440), 1);
        assert_eq!(
            sw_thread_cap(CpuBackend::Ffmpeg, &Codec::Hevc, 2560, 1440),
            2
        );
        assert_eq!(sw_thread_cap(CpuBackend::Vpx, &Codec::Vp9, 2560, 1440), 2);
        assert_eq!(sw_thread_cap(CpuBackend::Dav1d, &Codec::Av1, 2560, 1440), 2);

        // 4K: 2 for FFmpeg/libvpx, 3 for libdav1d.
        assert_eq!(
            sw_thread_cap(CpuBackend::Ffmpeg, &Codec::H264, 3840, 2160),
            2
        );
        assert_eq!(
            sw_thread_cap(CpuBackend::Ffmpeg, &Codec::Hevc, 3840, 2160),
            2
        );
        assert_eq!(sw_thread_cap(CpuBackend::Vpx, &Codec::Vp9, 3840, 2160), 2);
        assert_eq!(sw_thread_cap(CpuBackend::Dav1d, &Codec::Av1, 3840, 2160), 3);

        // Unknown dimensions fall back conservatively.
        assert_eq!(sw_thread_cap(CpuBackend::Ffmpeg, &Codec::H264, 0, 0), 1);
        assert_eq!(sw_thread_cap(CpuBackend::Ffmpeg, &Codec::Hevc, 0, 0), 2);
        assert!((1..=3).contains(&sw_threads(CpuBackend::Dav1d, &Codec::Av1, 3840, 2160)));
    }
}

#[cfg(test)]
mod real {
    use super::*;
    use crate::frame::FrameData;
    use crate::media::video::pipeline::Next;

    fn run_cpu(file: &str, decoders: &[&str]) {
        run(
            file,
            decoders,
            Settings {
                backend: Backend::Cpu,
                ..Settings::default()
            },
        );
    }

    /// GPU decode on the render node in NSC_TEST_GPU; without it the test is skipped.
    #[cfg(all(any(feature = "vulkan", feature = "vaapi"), target_os = "linux"))]
    fn run_gpu(file: &str) {
        let Some(node) = std::env::var_os("NSC_TEST_GPU") else {
            return;
        };
        run(
            file,
            &["Vulkan Video (GPU)", "VA-API (GPU)"],
            Settings {
                backend: Backend::Gpu,
                gpu_device: Some(node.into()),
                ..Settings::default()
            },
        );
    }

    fn run(file: &str, decoders: &[&str], s: Settings) {
        let Some(dir) = std::env::var_os("NSC_TEST_MEDIA").map(std::path::PathBuf::from) else {
            return;
        };
        let path = dir.join(file);
        if !path.exists() {
            return;
        }
        let mut p = match open_pipeline(&path, true, &s) {
            Ok(p) => p,
            Err(e) if e.contains("not found") => {
                eprintln!("{file}: {e} - skipping");
                return;
            }
            Err(e) => panic!("{file}: {e}"),
        };
        assert!(
            decoders.contains(&p.decoder_name()),
            "expected one of {decoders:?}, got {}",
            p.decoder_name()
        );
        let mut last = None;
        for n in 0..400 {
            let Next::Frame(f) = p.next_frame().unwrap() else {
                panic!("loop must not end")
            };
            #[allow(irrefutable_let_patterns)]
            let FrameData::Cpu(c) = &f.data else {
                panic!("expected a CPU frame")
            };
            assert_eq!((c.width, c.height), (640, 360));
            // NSC_DUMP=dir: save frame 60 as PNG to check the colors by eye
            if let (60, Some(d)) = (n, std::env::var_os("NSC_DUMP")) {
                let rgba: Vec<u8> = c
                    .pixels
                    .chunks(4)
                    .flat_map(|p| [p[2], p[1], p[0], p[3]])
                    .collect();
                crate::media::still::write_png(
                    &std::path::Path::new(&d).join(format!("{file}.png")),
                    c.width,
                    c.height,
                    &rgba,
                );
            }
            if let Some(prev) = last {
                assert!(
                    f.pts > prev,
                    "{file}: pts keep increasing across the loop: {prev:?} -> {:?}",
                    f.pts
                );
            }
            last = Some(f.pts);
        }
        assert!(last.unwrap() > std::time::Duration::from_secs(10));
    }

    #[cfg(any(feature = "cpu-ffmpeg", feature = "cpu-h264"))]
    #[test]
    fn h264_mp4_decodes_on_cpu() {
        run_cpu("h264.mp4", &["ffmpeg H.264 (CPU)", "openh264 (CPU)"]);
    }

    #[cfg(any(feature = "cpu-vpx", feature = "cpu-ffmpeg"))]
    #[test]
    fn vp9_webm_decodes_on_cpu() {
        run_cpu("vp9.webm", &["libvpx VP9 (CPU)", "ffmpeg VP9 (CPU)"]);
    }

    #[cfg(any(feature = "cpu-av1", feature = "cpu-ffmpeg"))]
    #[test]
    fn av1_mp4_decodes_on_cpu() {
        run_cpu("av1.mp4", &["libdav1d (CPU)", "ffmpeg AV1 (CPU)"]);
    }

    #[cfg(all(any(feature = "vulkan", feature = "vaapi"), target_os = "linux"))]
    #[test]
    fn h264_mp4_decodes_on_gpu() {
        run_gpu("h264.mp4");
    }

    /// With the compositor on the decoder's GPU the frames never leave video memory: RGB
    /// dma-bufs, a few buffers taking turns, scaled towards the size they are shown at.
    #[cfg(all(any(feature = "vulkan", feature = "vaapi"), target_os = "linux"))]
    #[test]
    fn frames_stay_in_video_memory_on_the_compositors_gpu() {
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
        let s = Settings {
            backend: Backend::Gpu,
            compositor: gpu::device_of_node(&node),
            gpu_device: Some(node),
            ..Settings::default()
        };
        assert!(s.compositor.is_some(), "the node has a device");
        let mut p = open_pipeline(&path, true, &s).unwrap();
        let mut buffers = std::collections::HashSet::new();
        for n in 0..300 {
            if n == 150 {
                p.set_target(300, 100); // half the size still covers it
            }
            let Next::Frame(f) = p.next_frame().unwrap() else {
                panic!("loop must not end")
            };
            let FrameData::DmaBuf(d) = &f.data else {
                panic!("frame {n} came through system memory")
            };
            match n {
                0..150 => assert_eq!((d.width, d.height), (640, 360), "frame {n}"),
                150..170 => {}
                _ => assert_eq!((d.width, d.height), (320, 180), "frame {n}"),
            }
            assert_eq!(d.planes.len(), 1, "one RGB plane");
            assert!(d.planes[0].stride >= d.width * 4);
            let fourcc = d.fourcc.to_le_bytes();
            assert!(
                matches!(&fourcc, b"XR24" | b"XB24"),
                "an opaque RGB format, got {}",
                String::from_utf8_lossy(&fourcc)
            );
            assert_ne!(d.buffer, 0);
            buffers.insert(d.buffer);
        }
        assert!(
            buffers.len() <= 16,
            "{} buffers for 300 frames: they must take turns",
            buffers.len()
        );
    }

    #[cfg(all(any(feature = "vulkan", feature = "vaapi"), target_os = "linux"))]
    #[test]
    fn vp9_webm_decodes_on_gpu() {
        run_gpu("vp9.webm");
    }

    #[cfg(all(any(feature = "vulkan", feature = "vaapi"), target_os = "linux"))]
    #[test]
    fn av1_mp4_decodes_on_gpu() {
        run_gpu("av1.mp4");
    }
}
