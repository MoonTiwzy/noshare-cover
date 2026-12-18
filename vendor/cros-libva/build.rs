// Copyright 2022 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

// noshare-cover: bindings are generated once in src/bindings_generated.rs and
// loaded at runtime via dlopen (src/dlopen.rs), so building needs no bindgen,
// clang, libva headers, or link-time libva/libva-drm libraries.

use std::env;

fn main() {
    println!("cargo::rerun-if-changed=build.rs");

    // Do not require dependencies when generating docs.
    if env::var("CARGO_DOC").is_ok() || env::var("DOCS_RS").is_ok() {
        return;
    }

    // The bindings come from VA-API 1.24 headers, newer than every version check here.
    for cfg in [
        "libva_1_16_or_higher",
        "libva_1_19_or_higher",
        "libva_1_20_or_higher",
        "libva_1_21_or_higher",
    ] {
        println!("cargo::rustc-check-cfg=cfg({cfg})");
        println!("cargo::rustc-cfg={cfg}");
    }
}
