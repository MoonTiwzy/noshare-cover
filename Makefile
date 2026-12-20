PLUGIN   := noshare-cover
prefix   ?= /usr/local
CARGO    ?= cargo

# Cargo's target directory: `target` here, or $(CARGO_TARGET_DIR) if set. hyprpm sets it
# outside its throwaway clone (hyprpm.toml): the Rust core doesn't use Hyprland's headers,
# so a rebuild after a Hyprland update reuses every compiled dependency.
TARGET   := $(or $(CARGO_TARGET_DIR),target)
RUST_LIB := $(TARGET)/release/libnoshare_cover.a
# What cargo compiles from this repo for each artifact, vendored crates included:
# re_mp4 goes into the core, vk-sys/cros-codecs/cros-codecs-vaapi/cros-libva into the GPU helper.
# Only files cargo reads, or make would rerun a cargo build that doesn't touch the output.
RUST_SRC := Cargo.toml Cargo.lock build.rs vendor/re_mp4/Cargo.toml $(shell find src vendor/re_mp4/src -name '*.rs')
# GPU decode helper: a single embedded .so (Vulkan Video + VA-API), loaded from a memfd.
# libvulkan.so.1, libva.so.2, and libgbm.so.1 are all dlopen-ed at runtime (0 DT_NEEDED
# GPU/media deps). NSC_VAAPI=0 builds the Vulkan-only helper; NSC_VULKAN=0 builds
# VA-API-only; setting both to 0 skips the GPU helper entirely. NSC_NVDEC=1 opts into
# the legacy CUDA/NVDEC backend (off by default; Vulkan Video handles NVIDIA without CUDA).
NSC_VULKAN ?= 1
NSC_VAAPI  ?= 1
NSC_NVDEC  ?= 0
NEED_GPU_HELPER := $(filter 1,$(NSC_VULKAN) $(NSC_VAAPI))
have = $(shell command -v $(1) >/dev/null 2>&1 && echo y)
havepc = $(shell pkg-config --exists $(1) 2>/dev/null && echo y)
MISSING :=
ifneq ($(shell $(CARGO) --version >/dev/null 2>&1 && echo y),y)
MISSING += cargo(pacman:rust)
endif
ifneq ($(call have,pkg-config),y)
MISSING += pkg-config(pacman:pkgconf)
endif
ifneq ($(call havepc,hyprland),y)
MISSING += hyprland-headers(hyprpm update / pacman:hyprland)
endif
ifneq ($(strip $(MISSING)),)
$(error noshare-cover: missing build dependencies: $(strip $(MISSING)). Arch: sudo pacman -S --needed rust pkgconf)
endif
HELPER     := $(TARGET)/release/libnoshare_cover_gpu.so
HELPER_SRC := Cargo.toml gpu-helper/Cargo.toml $(wildcard gpu-helper/*/Cargo.toml) vendor/cros-codecs/Cargo.toml vendor/cros-codecs-vaapi/Cargo.toml vendor/cros-libva/Cargo.toml $(shell find gpu-helper/src $(wildcard gpu-helper/*/src) vendor/cros-codecs/src vendor/cros-codecs-vaapi/src vendor/cros-libva/src -name '*.rs' 2>/dev/null)

# No build-time media library links: system codecs (libavcodec, libvulkan, libva, libgbm)
# are dlopen-ed lazily at runtime, and `ffmpeg` is invoked on demand for auto-optimization.
PKGS     := hyprland pixman-1 libdrm wayland-server egl hyprutils hyprgraphics aquamarine hyprlang
CXXFLAGS := -std=c++26 -fPIC -fno-gnu-unique -ffunction-sections -fdata-sections -Os -pipe -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers
# the version Hyprland shows in `hyprctl plugin list` comes from Cargo.toml, so it can't drift
VERSION  := $(shell sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
INCLUDES := $(shell pkg-config --cflags $(PKGS)) -Iinclude
# Rust std on Linux: pthread, dl, m.
LIBS     := -lpthread -ldl -lm
USE_LLD   := $(if $(call have,ld.lld),-fuse-ld=lld)
CARGO_LLD := $(if $(USE_LLD),$(if $(RUSTFLAGS),,RUSTFLAGS='-C link-arg=-fuse-ld=lld'))
# The whole Rust archive is hidden (--exclude-libs): its symbols aren't exported
# and don't clash with other plugins. The plugin itself links like any C++ plugin:
# Hyprland globals (inline variables like g_pHyprRenderer) must bind to the copy
# in the Hyprland binary, so a version script with `local: *` is not an option.
LDFLAGS  := $(strip -shared -Wl,--exclude-libs,ALL -Wl,--gc-sections -Wl,-s $(USE_LLD))

empty :=
space := $(empty) $(empty)
comma := ,
HELPER_FEAT_LIST := $(strip $(if $(filter 1,$(NSC_VAAPI)),vaapi) $(if $(filter 1,$(NSC_VULKAN)),vulkan))
CORE_FEAT_LIST   := $(strip $(if $(filter 1,$(NSC_VULKAN)),vulkan) $(if $(filter 1,$(NSC_VAAPI)),vaapi) $(if $(filter 1,$(NSC_NVDEC)),nvdec) cpu-ffmpeg)
CORE_FEATS_CSV   := $(subst $(space),$(comma),$(CORE_FEAT_LIST))
ALL_FEATS_CSV    := $(subst $(space),$(comma),$(strip $(addprefix noshare-cover-gpu/,$(HELPER_FEAT_LIST)) $(addprefix noshare-cover/,$(CORE_FEAT_LIST))))

FEATURES_KEY   := $(NSC_VULKAN):$(NSC_VAAPI):$(NSC_NVDEC)
FEATURES_STAMP := build/features.stamp
FEATURES_DIRTY := $(if $(filter $(FEATURES_KEY),$(shell cat $(FEATURES_STAMP) 2>/dev/null)),,FORCE)
RUST_STAMP     := build/rust.stamp

all: lib$(PLUGIN).so

$(FEATURES_STAMP): $(FEATURES_DIRTY)
	@mkdir -p build
	@printf '%s\n' '$(FEATURES_KEY)' > $@

# Build noshare-cover-gpu and noshare-cover concurrently in a single Cargo invocation when
# the GPU helper is enabled; the helper bytes are embedded at final link via .incbin
# (uncompressed so Nix's closure scanner sees baked NSC_LIB_* store paths).
ifneq ($(NEED_GPU_HELPER),)
EMBED_OBJ    := build/gpu_helper_embed.o
RUST_MISSING := $(if $(and $(wildcard $(RUST_LIB)),$(wildcard $(HELPER))),,FORCE)

$(RUST_STAMP): $(RUST_SRC) $(HELPER_SRC) $(FEATURES_STAMP) Cargo.lock $(RUST_MISSING)
	@mkdir -p build
	$(CARGO_LLD) NSC_GPU_HELPER_INCBIN=1 $(CARGO) build --release --locked -p noshare-cover-gpu -p noshare-cover --no-default-features --features $(ALL_FEATS_CSV)
	@touch $@

$(HELPER): $(RUST_STAMP)
	@test -f $@

$(RUST_LIB): $(RUST_STAMP)
	@test -f $@

build/gpu_helper_embed.o: $(HELPER) $(FEATURES_STAMP)
	@mkdir -p build
	@printf '.section .rodata.nsc_gpu_helper, "a", %%progbits\n.balign 16\n.global nsc_gpu_helper_start\n.hidden nsc_gpu_helper_start\nnsc_gpu_helper_start:\n.incbin "%s"\n.global nsc_gpu_helper_end\n.hidden nsc_gpu_helper_end\nnsc_gpu_helper_end:\n.section .note.GNU-stack, "", %%progbits\n' '$(abspath $(HELPER))' > build/gpu_helper_embed.S
	$(CXX) -c build/gpu_helper_embed.S -o $@
else
EMBED_OBJ    :=
RUST_MISSING := $(if $(wildcard $(RUST_LIB)),,FORCE)

$(RUST_STAMP): $(RUST_SRC) $(FEATURES_STAMP) Cargo.lock $(RUST_MISSING)
	@mkdir -p build
	$(CARGO_LLD) NSC_GPU_HELPER_INCBIN= $(CARGO) build --release --locked -p noshare-cover --no-default-features --features $(CORE_FEATS_CSV)
	@touch $@

$(RUST_LIB): $(RUST_STAMP)
	@test -f $@
endif

# The C++ shim: an object per shim/*.cpp in build/, compiled in parallel. The .d files make
# them depend on every header they include, Hyprland's too, so new headers rebuild them.
# Only main.cpp embeds NSC_VERSION; a content-guarded stamp prevents unrelated Cargo.toml
# edits from triggering C++ recompiles.
SHIM_OBJ      := $(patsubst shim/%.cpp,build/%.o,$(wildcard shim/*.cpp))
VERSION_STAMP := build/version.stamp

$(VERSION_STAMP): Cargo.toml
	@mkdir -p build
	@if [ ! -f $@ ] || [ "$$(cat $@)" != '$(VERSION)' ]; then printf '%s\n' '$(VERSION)' > $@; fi

build/main.o: shim/main.cpp $(VERSION_STAMP)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -DNSC_VERSION='"$(VERSION)"' $(INCLUDES) -MMD -MP -c $< -o $@

build/%.o: shim/%.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCLUDES) -MMD -MP -c $< -o $@

-include $(SHIM_OBJ:.o=.d)

lib$(PLUGIN).so: $(SHIM_OBJ) $(EMBED_OBJ) $(RUST_LIB) $(FEATURES_STAMP)
	$(CXX) $(CXXFLAGS) $(SHIM_OBJ) $(EMBED_OBJ) $(RUST_LIB) -o $@ $(LDFLAGS) $(LIBS)

test:
	$(CARGO) test --locked --workspace

install: all
	install -Dm755 lib$(PLUGIN).so $(prefix)/lib/lib$(PLUGIN).so
	ln -sfn lib$(PLUGIN).so $(prefix)/lib/$(PLUGIN).so

# local copy; Nix never calls this target
local: all
	install -Dm755 lib$(PLUGIN).so $(HOME)/.config/hypr/plugins/$(PLUGIN).so

clean:
	rm -rf lib$(PLUGIN).so build
	$(CARGO) clean

FORCE:

.PHONY: all test install local clean FORCE
