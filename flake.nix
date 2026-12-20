{
  description = "Hyprland plugin: image or video instead of the no_screen_share black box (Rust core)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    # packages.default builds against this Hyprland. Point it at yours so they match:
    #   inputs.noshare-cover.inputs.hyprland.follows = "hyprland";
    # (no nixpkgs.follows here: Hyprland then comes prebuilt from hyprland.cachix.org)
    # v0.57.0, the oldest Hyprland the shim builds against
    hyprland.url = "github:hyprwm/Hyprland/0aa6745f705f2c4b0a5004eb019ef76e5bbdb426";
  };

  outputs =
    {
      self,
      nixpkgs,
      hyprland,
    }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
      ];
      forAll = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});

      # The plugin must be built against the same headers as the running
      # Hyprland (otherwise it refuses to load), so hyprland is a parameter.
      mkNoshareCover =
        pkgs: hyprlandPkg:
        let
          lib = pkgs.lib;
        in
        pkgs.hyprlandPlugins.mkHyprlandPlugin {
          hyprland = hyprlandPkg;
          pluginName = "noshare-cover";
          version = "2.4.1";
          src = self;

          # Rust deps from Cargo.lock, no network needed in the sandbox
          cargoDeps = pkgs.rustPlatform.importCargoLock { lockFile = ./Cargo.lock; };
          nativeBuildInputs = [
            pkgs.cargo
            pkgs.rustc
            pkgs.rustPlatform.cargoSetupHook
          ];
          enableParallelBuilding = true;

          # Runtime decoder/GPU loaders are dlopen-ed and the ffmpeg CLI runs background video
          # optimization; on NixOS they can't be found by soname or PATH alone, so embed store
          # paths (the plugin keeps working if any backend is unused, falling back cleanly).
          # lib.getLib / lib.getBin handle multi-output packages like ffmpeg-headless cleanly.
          env = {
            NSC_LIB_AVCODEC = "${lib.getLib pkgs.ffmpeg-headless}/lib/libavcodec.so";
            NSC_FFMPEG_BIN = "${lib.getBin pkgs.ffmpeg-headless}/bin/ffmpeg";
            NSC_LIB_VULKAN = "${lib.getLib pkgs.vulkan-loader}/lib/libvulkan.so.1";
            NSC_LIB_VA = "${lib.getLib pkgs.libva}/lib/libva.so.2";
            NSC_LIB_VA_DRM = "${lib.getLib pkgs.libva}/lib/libva-drm.so.2";
            NSC_LIB_GBM = "${lib.getLib (pkgs.libgbm or pkgs.mesa)}/lib/libgbm.so.1";
          };

          # Remove any local .so in the tree so make doesn't treat it as up to date,
          # and fail loudly if a nixpkgs output split or soname bump breaks any runtime path.
          preBuild = ''
            rm -f libnoshare-cover.so
            for var in NSC_LIB_AVCODEC NSC_LIB_VULKAN NSC_LIB_VA NSC_LIB_VA_DRM NSC_LIB_GBM; do
              p="''${!var}"
              if [ ! -e "$p" ]; then
                echo "noshare-cover: $var=$p does not exist" >&2
                exit 1
              fi
            done
            if [ ! -x "$NSC_FFMPEG_BIN" ]; then
              echo "noshare-cover: NSC_FFMPEG_BIN=$NSC_FFMPEG_BIN is not executable" >&2
              exit 1
            fi
          '';
          makeFlags = [ "prefix=${placeholder "out"}" ];

          doCheck = true;
          checkPhase = ''
            runHook preCheck
            PATH="${lib.getBin pkgs.ffmpeg-headless}/bin:$PATH" \
              cargo test --release --locked --offline --workspace
            runHook postCheck
          '';

          meta = {
            description = "Image or video instead of the no_screen_share black box";
            homepage = "https://github.com/MoonTiwzy/noshare-cover";
            license = nixpkgs.lib.licenses.gpl3Only;
          };
        };
    in
    {
      packages = forAll (pkgs: {
        # Hyprland from the hyprwm flake (the `hyprland` input), what most Hyprland-on-Nix
        # setups run
        default = mkNoshareCover pkgs hyprland.packages.${pkgs.stdenv.hostPlatform.system}.hyprland;
        # Hyprland from nixpkgs (programs.hyprland.enable without the hyprwm flake)
        nixpkgs = mkNoshareCover pkgs pkgs.hyprland;
        hyprland-git = self.packages.${pkgs.stdenv.hostPlatform.system}.default; # old name
      });

      # pkgs.hyprlandPlugins.noshare-cover against final.hyprland
      overlays.default = final: prev: {
        hyprlandPlugins = prev.hyprlandPlugins // {
          noshare-cover = mkNoshareCover final final.hyprland;
        };
      };

      # custom Hyprland build: noshare-cover.lib.mkNoshareCover pkgs config.programs.hyprland.package
      lib = { inherit mkNoshareCover; };

      # Home Manager: the plugin is always built against the Hyprland you actually run,
      # so the ABI matches whether Hyprland comes from nixpkgs or the hyprwm flake.
      #   imports = [ inputs.noshare-cover.homeManagerModules.default ];
      #   programs.noshare-cover.enable = true;
      homeManagerModules.default =
        {
          config,
          lib,
          pkgs,
          ...
        }@args:
        let
          cfg = config.programs.noshare-cover;
          hmHyprland = config.wayland.windowManager.hyprland.package;
          # When the NixOS module (programs.hyprland) is enabled, the session runs that
          # Hyprland through /run/wrappers, so it wins over the Home Manager one.
          osCfg = (args.osConfig or { }).programs.hyprland or { };
          osHyprland = if osCfg.enable or false then osCfg.package or null else null;
          hyprlandPkg =
            if cfg.hyprlandPackage != null then
              cfg.hyprlandPackage
            else if osHyprland != null then
              osHyprland
            else if hmHyprland != null then
              hmHyprland
            else
              pkgs.hyprland;
        in
        {
          options.programs.noshare-cover = {
            enable = lib.mkEnableOption "noshare-cover, built against the Hyprland in use";
            hyprlandPackage = lib.mkOption {
              type = lib.types.nullOr lib.types.package;
              default = null;
              description = "Hyprland to build against. Default: the system programs.hyprland.package when that module is enabled, then wayland.windowManager.hyprland.package, then pkgs.hyprland.";
            };
            package = lib.mkOption {
              type = lib.types.package;
              readOnly = true;
              default = mkNoshareCover pkgs hyprlandPkg;
              description = "The built plugin.";
            };
          };
          config = lib.mkIf cfg.enable {
            wayland.windowManager.hyprland.plugins = [ cfg.package ];
          };
        };

      devShells = forAll (pkgs: {
        default = pkgs.mkShell {
          packages = [
            pkgs.cargo
            pkgs.rustc
            pkgs.clippy
            pkgs.rustfmt
            pkgs.pkg-config
          ];
        };
      });
    };
}
