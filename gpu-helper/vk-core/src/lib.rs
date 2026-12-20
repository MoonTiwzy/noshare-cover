//! Vulkan Video infrastructure shared by codec pipelines in `noshare-cover-gpu`:
//! device/queue setup, video session/DPB, compute conversion, output ring, SPIR-V shaders,
//! and the standalone VP9 frame header parser.

pub mod compute;
pub mod device;
pub mod output;
pub mod session;
pub mod shader;
pub mod vp9_parser;
