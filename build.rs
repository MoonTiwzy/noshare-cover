// Embeds the GPU decode helper (gpu-helper: Vulkan Video + VA-API) into the plugin.
//
// Two embedding modes are supported:
// - `NSC_GPU_HELPER_INCBIN=1` (used by the Makefile): enables `cfg(nsc_gpu_incbin)` so
//   `gpu_helper.rs` reads `nsc_gpu_helper_start`/`nsc_gpu_helper_end` linked from
//   `build/gpu_helper_embed.S` (.incbin). This lets Cargo compile `noshare-cover` and
//   `noshare-cover-gpu` in parallel in a single invocation.
// - `NSC_GPU_HELPER=<path>`: copies the helper into `OUT_DIR/gpu-helper.so` and enables
//   `cfg(nsc_gpu_embedded)` for `include_bytes!`.
//
// Without either variable (`cargo test`, builds with `NSC_VULKAN=0 NSC_VAAPI=0`), neither
// cfg is set and the plugin reports the missing helper cleanly at runtime.
use std::path::PathBuf;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(nsc_gpu_incbin)");
    println!("cargo::rustc-check-cfg=cfg(nsc_gpu_embedded)");
    println!("cargo::rerun-if-env-changed=NSC_GPU_HELPER_INCBIN");
    println!("cargo::rerun-if-env-changed=NSC_GPU_HELPER");

    if std::env::var("NSC_GPU_HELPER_INCBIN").as_deref() == Ok("1") {
        println!("cargo::rustc-cfg=nsc_gpu_incbin");
        return;
    }

    let Some(src) = std::env::var_os("NSC_GPU_HELPER")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
    else {
        return;
    };
    println!("cargo::rerun-if-changed={}", src.display());
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR")).join("gpu-helper.so");
    std::fs::copy(&src, &out).unwrap_or_else(|e| panic!("NSC_GPU_HELPER={}: {e}", src.display()));
    println!("cargo::rustc-cfg=nsc_gpu_embedded");
}
