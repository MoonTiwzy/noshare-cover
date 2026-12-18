PLUGIN   := noshare-cover
prefix   ?= /usr/local
CARGO    ?= cargo

# Cargo's target directory: `target` here, or $(CARGO_TARGET_DIR) if set. hyprpm sets it
# outside its throwaway clone (hyprpm.toml): the Rust core doesn't use Hyprland's headers,
# so a rebuild after a Hyprland update reuses every compiled dependency.
TARGET   := $(or $(CARGO_TARGET_DIR),target)
RUST_LIB := $(TARGET)/release/libnoshare_cover.a
# What cargo compiles from this repo for each artifact, vendored crates ([patch] in
# Cargo.toml) included: re_mp4 goes into the core, cros-codecs/cros-libva into the GPU helper.
# Only files cargo reads, or make would rerun a cargo build that doesn't touch the output.
RUST_SRC := Cargo.toml Cargo.lock build.rs vendor/re_mp4/Cargo.toml $(shell find src vendor/re_mp4/src -name '*.rs')
# GPU decode helper: a single embedded .so (Vulkan Video + VA-API), loaded from a memfd.
# libvulkan.so.1 and libva.so.2 are dlopen-ed at runtime (0 DT_NEEDED); VA-API (NSC_VAAPI=1)
# still links libgbm.so.1. NSC_VAAPI=0 builds the Vulkan-only helper (no gbm needed);
# NSC_VULKAN=0 builds VA-API-only; setting both to 0 skips the GPU helper entirely.
NSC_VULKAN ?= 1
NSC_VAAPI  ?= 1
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
# rav1d (AV1 on the CPU) assembles its x86 kernels with nasm; on ARM the C compiler does
# it, other architectures get no assembly. The architecture is the one cargo builds for.
RUST_ARCH := $(shell $(or $(RUSTC),rustc) --print cfg 2>/dev/null | sed -n 's/^target_arch="\(.*\)"$$/\1/p')
NEED_NASM := $(filter x86 x86_64 i386 i486 i586 i686,$(or $(RUST_ARCH),$(shell uname -m)))
ifneq ($(NEED_NASM),)
ifneq ($(call have,nasm),y)
MISSING += nasm(pacman:nasm)
endif
endif
ifneq ($(call havepc,hyprland),y)
MISSING += hyprland-headers(hyprpm update / pacman:hyprland)
endif
ifeq ($(NSC_VAAPI),1)
ifneq ($(call havepc,gbm),y)
MISSING += gbm(pacman:mesa)
endif
endif
ifneq ($(strip $(MISSING)),)
$(error noshare-cover: missing build dependencies: $(strip $(MISSING)). Arch: sudo pacman -S --needed rust pkgconf $(if $(NEED_NASM),nasm )$(if $(filter 1,$(NSC_VAAPI)),mesa). Without VA-API: make NSC_VAAPI=0)
endif
HELPER     := $(TARGET)/release/libnoshare_cover_gpu.so
HELPER_SRC := Cargo.toml gpu-helper/Cargo.toml vendor/cros-codecs/Cargo.toml vendor/cros-libva/Cargo.toml vendor/cros-libva/build.rs $(shell find gpu-helper/src vendor/cros-codecs/src vendor/cros-libva/src -name '*.rs')

# No ffmpeg/cairo/libjpeg/giflib: all media handling lives in the Rust core.
PKGS     := hyprland pixman-1 libdrm wayland-server egl hyprutils hyprgraphics aquamarine hyprlang
CXXFLAGS := -std=c++26 -fPIC -fno-gnu-unique -ffunction-sections -fdata-sections -O2 -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers
# the version Hyprland shows in `hyprctl plugin list` comes from Cargo.toml, so it can't drift
VERSION  := $(shell sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
INCLUDES := $(shell pkg-config --cflags $(PKGS)) -Iinclude
# Rust std on Linux: pthread, dl, m. Vulkan/VA-API/dav1d/openh264 come with the decoders.
LIBS     := -lpthread -ldl -lm
# The whole Rust archive is hidden (--exclude-libs): its symbols aren't exported
# and don't clash with other plugins. The plugin itself links like any C++ plugin:
# Hyprland globals (inline variables like g_pHyprRenderer) must bind to the copy
# in the Hyprland binary, so a version script with `local: *` is not an option.
LDFLAGS  := -shared -Wl,--exclude-libs,ALL -Wl,--gc-sections

empty :=
space := $(empty) $(empty)
comma := ,
HELPER_FEAT_LIST := $(strip $(if $(filter 1,$(NSC_VAAPI)),vaapi) $(if $(filter 1,$(NSC_VULKAN)),vulkan))
HELPER_FEATS_CSV := $(subst $(space),$(comma),$(HELPER_FEAT_LIST))
CORE_FEAT_LIST   := $(strip $(if $(filter 1,$(NSC_VULKAN)),vulkan) $(if $(filter 1,$(NSC_VAAPI)),vaapi) nvdec cpu-av1 cpu-h264 cpu-vpx)
CORE_FEATS_CSV   := $(subst $(space),$(comma),$(CORE_FEAT_LIST))

all: lib$(PLUGIN).so

ifneq ($(NEED_GPU_HELPER),)
ifeq ($(NSC_VAAPI)$(NSC_VULKAN),11)
$(HELPER): $(HELPER_SRC) Cargo.lock
	$(CARGO) build --release --locked -p noshare-cover-gpu

$(RUST_LIB): $(RUST_SRC) $(HELPER)
	NSC_GPU_HELPER=$(abspath $(HELPER)) $(CARGO) build --release --locked -p noshare-cover
else
$(HELPER): $(HELPER_SRC) Cargo.lock
	$(CARGO) build --release --locked -p noshare-cover-gpu --no-default-features --features $(HELPER_FEATS_CSV)

$(RUST_LIB): $(RUST_SRC) $(HELPER)
	NSC_GPU_HELPER=$(abspath $(HELPER)) $(CARGO) build --release --locked -p noshare-cover --no-default-features --features $(CORE_FEATS_CSV)
endif
else
$(RUST_LIB): $(RUST_SRC)
	$(CARGO) build --release --locked -p noshare-cover --no-default-features --features $(CORE_FEATS_CSV)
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

lib$(PLUGIN).so: $(SHIM_OBJ) $(RUST_LIB)
	$(CXX) $(CXXFLAGS) $(SHIM_OBJ) $(RUST_LIB) -o $@ $(LDFLAGS) $(LIBS)

test:
	$(CARGO) test --locked

install: all
	install -Dm755 lib$(PLUGIN).so $(prefix)/lib/lib$(PLUGIN).so
	ln -sfn lib$(PLUGIN).so $(prefix)/lib/$(PLUGIN).so

# local copy; Nix never calls this target
local: all
	install -Dm755 lib$(PLUGIN).so $(HOME)/.config/hypr/plugins/$(PLUGIN).so

clean:
	rm -rf lib$(PLUGIN).so build
	$(CARGO) clean

.PHONY: all test install local clean
