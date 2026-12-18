//! Picks the demuxer and decoder for a file and settings.
//!
//! Priority order:
//! - `backend = auto`:
//!   1. Vulkan Video across all GPUs including NVIDIA (compositor GPU first, zero CUDA,
//!      zero-copy DMA-BUF on compositor GPU, skipped for VP8).
//!   2. VA-API across non-NVIDIA GPUs only (never pulls `nvidia-vaapi-driver` / `libcuda`).
//!   3. Software CPU (`rav1d`, `openh264`, `libvpx`).
//!   4. NVDEC strictly as a last resort (codecs with no CPU decoder such as HEVC, or an
//!      explicitly pinned NVIDIA `gpu_device` when Vulkan Video failed).
//! - `backend = gpu`: Vulkan Video -> VA-API (non-NVIDIA) -> NVDEC -> VA-API (NVIDIA);
//!   never falls back to CPU.
//! - `backend = cpu`: software only.
//!
//! When an earlier decoder opens for the codec and rejects the stream at the first
//! packets (for example 10-bit H.264 High10 or HEVC 4:2:2), `Pipeline` cascades through
//! every remaining candidate automatically before the first frame.

use std::path::{Path, PathBuf};

use super::pipeline::{Codec, Decoder, Demuxer, Pipeline, Spare, VideoInfo};
use crate::config::{Backend, Settings};
use crate::gpu;

#[derive(Debug, Clone, PartialEq, Eq)]
struct NodeInfo {
    path: PathBuf,
    shared: bool,
    nvidia: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Candidate {
    Vulkan { node: PathBuf, shared: bool },
    Vaapi { node: PathBuf, shared: bool },
    Cpu,
    Nvdec { node: PathBuf },
}

impl Candidate {
    fn label(&self) -> &'static str {
        match self {
            Self::Vulkan { .. } => "GPU Vulkan",
            Self::Vaapi { .. } => "GPU VA-API",
            Self::Cpu => "CPU",
            Self::Nvdec { .. } => "GPU NVDEC",
        }
    }

    fn open(&self, info: &VideoInfo) -> Result<Box<dyn Decoder>, String> {
        match self {
            Self::Vulkan { node, shared } => open_vulkan(info, node, *shared),
            Self::Vaapi { node, shared } => open_vaapi(&info.codec, node, *shared),
            Self::Cpu => open_sw(info),
            Self::Nvdec { node } => open_nvdec(&info.codec, node),
        }
    }
}

/// Pure priority planner, separated from device I/O so every vendor/backend/codec matrix
/// can be unit-tested without opening any GPU node.
fn plan_candidates(
    codec: &Codec,
    backend: Backend,
    nodes: &[NodeInfo],
    explicit_device: bool,
) -> Vec<Candidate> {
    if backend == Backend::Cpu {
        return vec![Candidate::Cpu];
    }

    let mut plan = Vec::new();

    // 1. Vulkan Video across all GPUs (incl. NVIDIA), compositor GPU first.
    // Vulkan Video has no VP8 decode extension.
    if !matches!(codec, Codec::Vp8 | Codec::Other(_)) {
        for n in nodes {
            plan.push(Candidate::Vulkan {
                node: n.path.clone(),
                shared: n.shared,
            });
        }
    }

    // 2. VA-API on non-NVIDIA GPUs only (avoids nvidia-vaapi-driver pulling libcuda).
    if !matches!(codec, Codec::Other(_)) {
        for n in nodes.iter().filter(|n| !n.nvidia) {
            plan.push(Candidate::Vaapi {
                node: n.path.clone(),
                shared: n.shared,
            });
        }
    }

    match backend {
        Backend::Auto => {
            // 3. Software CPU fallback.
            plan.push(Candidate::Cpu);
            // 4. NVDEC strictly as a last resort: only when no CPU decoder exists (HEVC)
            //    or the user explicitly pinned an NVIDIA gpu_device.
            if matches!(codec, Codec::Hevc) || explicit_device {
                for n in nodes.iter().filter(|n| n.nvidia) {
                    plan.push(Candidate::Nvdec {
                        node: n.path.clone(),
                    });
                }
            }
        }
        Backend::Gpu => {
            // 3. NVDEC on NVIDIA nodes (still GPU-only, never CPU).
            if !matches!(codec, Codec::Other(_)) {
                for n in nodes.iter().filter(|n| n.nvidia) {
                    plan.push(Candidate::Nvdec {
                        node: n.path.clone(),
                    });
                }
                // 4. Explicit VA-API on NVIDIA only after Vulkan and NVDEC.
                for n in nodes.iter().filter(|n| n.nvidia) {
                    plan.push(Candidate::Vaapi {
                        node: n.path.clone(),
                        shared: n.shared,
                    });
                }
            }
        }
        Backend::Cpu => unreachable!(),
    }

    plan
}

pub fn open_pipeline(path: &Path, looped: bool, settings: &Settings) -> Result<Pipeline, String> {
    let demux = open_demuxer(path)?;
    let (decoder, spares) = open_decoder_with_spares(demux.info(), settings)?;
    Ok(Pipeline::new(demux, decoder, looped).with_spares(spares))
}

fn open_demuxer(path: &Path) -> Result<Box<dyn Demuxer>, String> {
    super::demux::open(path)
}

/// Software decoder thread count scaled by frame area so small covers don't
/// spawn 4 idle worker threads each.
#[cfg_attr(
    not(any(feature = "cpu-av1", feature = "cpu-vpx", test)),
    allow(dead_code)
)]
fn sw_threads(width: u32, height: u32) -> usize {
    let pixels = u64::from(width) * u64::from(height);
    let max = if pixels == 0 {
        2
    } else if pixels <= 1280 * 720 {
        1
    } else if pixels <= 2560 * 1440 {
        2
    } else {
        4
    };
    std::thread::available_parallelism().map_or(max.min(2), |n| n.get().clamp(1, max))
}

fn open_decoder_with_spares(
    info: &VideoInfo,
    settings: &Settings,
) -> Result<(Box<dyn Decoder>, Vec<Spare>), String> {
    let mut reasons = Vec::new();
    let mut nodes = Vec::new();

    if matches!(settings.backend, Backend::Auto | Backend::Gpu) {
        let compositor = settings.compositor.as_deref();
        match gpu::render_node_order(settings.gpu_device.as_deref(), compositor) {
            Ok(ordered) => {
                for path in ordered {
                    // Decoded on the compositor's own GPU, frames stay in video memory.
                    let shared =
                        compositor.is_some() && gpu::device_of_node(&path).as_deref() == compositor;
                    let nvidia = gpu::node_is_nvidia(&path);
                    nodes.push(NodeInfo {
                        path,
                        shared,
                        nvidia,
                    });
                }
            }
            Err(e) => reasons.push(format!("GPU: {e}")),
        }
    }

    let plan = plan_candidates(
        &info.codec,
        settings.backend,
        &nodes,
        settings.gpu_device.is_some(),
    );
    let mut iter = plan.into_iter();
    while let Some(cand) = iter.next() {
        match cand.open(info) {
            Ok(decoder) => {
                let spares = iter
                    .map(|next| {
                        let label = next.label();
                        Spare::new(label, move |vi| next.open(vi))
                    })
                    .collect();
                return Ok((decoder, spares));
            }
            Err(e) => reasons.push(format!("{}: {e}", cand.label())),
        }
    }

    if reasons.is_empty() {
        reasons.push(format!(
            "GPU: no hardware decoder supports {:?}",
            info.codec
        ));
    }
    Err(reasons.join("; "))
}

#[cfg_attr(
    not(all(feature = "vulkan", target_os = "linux")),
    allow(unused_variables)
)]
fn open_vulkan(info: &VideoInfo, node: &Path, shared: bool) -> Result<Box<dyn Decoder>, String> {
    #[cfg(all(feature = "vulkan", target_os = "linux"))]
    {
        Ok(Box::new(super::decode::vulkan::VulkanDecoder::new(
            &info.codec,
            node,
            info.width,
            info.height,
            shared,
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
            "NVDEC is not available in this build ({codec:?}, {})",
            node.display()
        ))
    }
}

fn open_sw(info: &VideoInfo) -> Result<Box<dyn Decoder>, String> {
    // YUV frames -> premultiplied BGRA in a single pass (yuv.rs).
    #[cfg(any(feature = "cpu-av1", feature = "cpu-vpx"))]
    let threads = sw_threads(info.width, info.height);
    match &info.codec {
        #[cfg(feature = "cpu-av1")]
        Codec::Av1 => Ok(Box::new(super::decode::av1::Av1Decoder::with_threads(
            threads,
        )?)),
        #[cfg(feature = "cpu-h264")]
        Codec::H264 => Ok(Box::new(super::decode::h264::H264Decoder::new()?)),
        #[cfg(feature = "cpu-vpx")]
        Codec::Vp8 | Codec::Vp9 => Ok(Box::new(super::decode::vpx::VpxDecoder::with_threads(
            &info.codec,
            threads,
        )?)),
        codec => Err(format!(
            "software decoder for {codec:?} is not wired up yet"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(codec: Codec) -> VideoInfo {
        VideoInfo {
            width: 1280,
            height: 720,
            duration: None,
            codec,
        }
    }

    fn hybrid_nodes() -> Vec<NodeInfo> {
        vec![
            NodeInfo {
                path: PathBuf::from("/dev/dri/renderD128"),
                shared: true,
                nvidia: true,
            },
            NodeInfo {
                path: PathBuf::from("/dev/dri/renderD129"),
                shared: false,
                nvidia: false,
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
        let err = open_decoder_with_spares(&info(Codec::Av1), &s)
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
        let err = open_decoder_with_spares(&info(Codec::Other("V_TEST".into())), &s)
            .err()
            .unwrap();
        assert!(err.contains("GPU") && err.contains("CPU"), "{err}");
    }

    #[test]
    fn auto_prefers_vulkan_all_gpus_then_non_nvidia_vaapi_then_cpu_without_cuda() {
        let nodes = hybrid_nodes();
        let h264 = plan_candidates(&Codec::H264, Backend::Auto, &nodes, false);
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
                Candidate::Cpu,
            ]
        );

        // VP8 skips Vulkan Video, tries non-NVIDIA VA-API then CPU (never NVIDIA CUDA).
        let vp8 = plan_candidates(&Codec::Vp8, Backend::Auto, &nodes, false);
        assert_eq!(
            vp8,
            vec![
                Candidate::Vaapi {
                    node: PathBuf::from("/dev/dri/renderD129"),
                    shared: false,
                },
                Candidate::Cpu,
            ]
        );

        // HEVC adds NVDEC strictly as last resort after CPU.
        let hevc = plan_candidates(&Codec::Hevc, Backend::Auto, &nodes, false);
        assert_eq!(
            hevc,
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
                Candidate::Cpu,
                Candidate::Nvdec {
                    node: PathBuf::from("/dev/dri/renderD128"),
                },
            ]
        );
    }

    #[test]
    fn gpu_mode_tries_vulkan_vaapi_nvdec_and_never_cpu() {
        let nodes = hybrid_nodes();
        let gpu = plan_candidates(&Codec::Av1, Backend::Gpu, &nodes, false);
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
                Candidate::Nvdec {
                    node: PathBuf::from("/dev/dri/renderD128"),
                },
                Candidate::Vaapi {
                    node: PathBuf::from("/dev/dri/renderD128"),
                    shared: true,
                },
            ]
        );
        assert!(!gpu.contains(&Candidate::Cpu));
    }

    #[test]
    fn cpu_mode_only_plans_cpu() {
        let nodes = hybrid_nodes();
        assert_eq!(
            plan_candidates(&Codec::H264, Backend::Cpu, &nodes, false),
            vec![Candidate::Cpu]
        );
    }

    #[test]
    fn sw_threads_scales_with_resolution() {
        assert_eq!(sw_threads(720, 540), 1);
        assert_eq!(sw_threads(1280, 720), 1);
        assert!(sw_threads(1920, 1080) <= 2);
        assert!(sw_threads(2560, 1440) <= 2);
        assert!(sw_threads(3840, 2160) <= 4);
        assert!((1..=2).contains(&sw_threads(0, 0)));
    }
}

#[cfg(test)]
mod real {
    use super::*;
    use crate::frame::FrameData;
    use crate::media::video::pipeline::Next;

    fn run_cpu(file: &str, decoder: &str) {
        run(
            file,
            &[decoder],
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

    #[cfg(feature = "cpu-h264")]
    #[test]
    fn h264_mp4_decodes_on_cpu() {
        run_cpu("h264.mp4", "openh264 (CPU)");
    }

    #[cfg(feature = "cpu-vpx")]
    #[test]
    fn vp9_webm_decodes_on_cpu() {
        run_cpu("vp9.webm", "libvpx VP9 (CPU)");
    }

    #[cfg(feature = "cpu-av1")]
    #[test]
    fn av1_mp4_decodes_on_cpu() {
        run_cpu("av1.mp4", "rav1d (CPU)");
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
