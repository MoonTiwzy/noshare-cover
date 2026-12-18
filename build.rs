// Embeds the GPU decode helper (gpu-helper: Vulkan Video + VA-API) into the plugin.
//
// The Makefile builds libnoshare_cover_gpu.so first, then the core with
// NSC_GPU_HELPER=<path> (NSC_VAAPI_HELPER is kept as an env alias).
// Without either variable (cargo test, Windows, builds without GPU helpers) the
// plugin builds without an embedded helper and reports that cleanly at runtime.
use std::path::PathBuf;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(nsc_gpu_embedded)");
    println!("cargo::rerun-if-env-changed=NSC_GPU_HELPER");
    println!("cargo::rerun-if-env-changed=NSC_VAAPI_HELPER");

    let Some(src) = std::env::var_os("NSC_GPU_HELPER")
        .or_else(|| std::env::var_os("NSC_VAAPI_HELPER"))
        .map(PathBuf::from)
    else {
        return;
    };
    println!("cargo::rerun-if-changed={}", src.display());
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR")).join("gpu-helper.so");
    std::fs::copy(&src, &out).unwrap_or_else(|e| panic!("NSC_GPU_HELPER={}: {e}", src.display()));
    println!("cargo::rustc-cfg=nsc_gpu_embedded");
}
