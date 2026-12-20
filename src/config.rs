//! Plugin settings and per-window playback parameters.
//!
//! Global values live in `plugin:no_screen_share_cover:*`; a window rule can
//! override `path_cover`, `speed` and `loop`. The decode backend and GPU are
//! global only: they are a property of the machine, not of a window.

use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};

/// Where to decode video.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Backend {
    /// GPU if present and it supports the codec, otherwise CPU (never CUDA/NVDEC).
    #[default]
    Auto,
    /// GPU only (Vulkan / non-NVIDIA VA-API). No silent fallback to CPU or CUDA.
    Gpu,
    /// CPU only.
    Cpu,
    /// Vulkan Video only.
    Vulkan,
    /// VA-API only (explicit opt-in; allows NVIDIA VA-API).
    Vaapi,
    /// NVDEC / CUDA only (explicit opt-in; allocates a CUDA context in VRAM).
    Nvdec,
}

impl Backend {
    /// Parses a config value. An unknown word yields `None` so the caller can
    /// show a clear error instead of silently picking something else.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Some(Self::Auto),
            "gpu" | "hw" | "hardware" => Some(Self::Gpu),
            "cpu" | "sw" | "software" => Some(Self::Cpu),
            "vulkan" | "vk" => Some(Self::Vulkan),
            "vaapi" | "va" => Some(Self::Vaapi),
            "nvdec" | "cuda" => Some(Self::Nvdec),
            _ => None,
        }
    }
}

/// OpenGL context driver and device UUIDs queried from `GL_EXT_memory_object`,
/// used to match Vulkan Video `OPAQUE_FD` exports against the compositor's GL device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlUuids {
    pub driver: [u8; 16],
    pub devices: Vec<[u8; 16]>,
}

/// Global plugin settings (already parsed and validated).
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// Default media for windows without their own rule.
    pub path_cover: PathBuf,
    pub looped: bool,
    pub speed: f64,
    /// Output frame-rate cap in frames per second (`0` = native/unlimited, clamped `0..=240`).
    pub max_fps: u16,
    pub backend: Backend,
    /// Specific render node (`/dev/dri/renderD129`). `None` picks one automatically.
    pub gpu_device: Option<PathBuf>,
    /// The GPU the compositor draws with (`gpu::device_of_dev`), if the shim knows it.
    /// A video decoded on that GPU is shown straight from video memory, unless its stream
    /// names the BT.2020 matrix.
    pub compositor: Option<PathBuf>,
    /// Compositor supports direct GLES3 NV12 (`GL_R8` + `GL_RG8`) upload for CPU video frames.
    pub cpu_nv12: bool,
    /// DRM format modifiers supported by the compositor for both `DRM_FORMAT_R8` and
    /// `DRM_FORMAT_GR88` (non-external-only), used for 2-plane GPU NV12 DMA-BUF export.
    pub nv12_mods: Vec<u64>,
    /// OpenGL driver/device UUIDs for `GL_EXT_memory_object_fd` (`OPAQUE_FD`) NV12 interop.
    pub gl_uuids: Option<GlUuids>,
    /// Automatically optimize heavy/suboptimal short video covers in the background into
    /// fast H.264 8-bit 4:2:0 `refs=1, bf=0` (RAM-only `memfd` by default).
    pub optimize: bool,
    /// Optional persistent cache directory for optimized videos (`None` = RAM-only `memfd`).
    pub optimize_cache_dir: Option<PathBuf>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            path_cover: default_media_path(),
            looped: true,
            speed: 1.0,
            max_fps: 0,
            backend: Backend::Auto,
            gpu_device: None,
            compositor: None,
            cpu_nv12: false,
            nv12_mods: Vec::new(),
            gl_uuids: None,
            optimize: true,
            optimize_cache_dir: None,
        }
    }
}

/// Raw values as returned by the Hyprland config.
#[derive(Debug, Clone, Default)]
pub struct RawSettings<'a> {
    pub path_cover: &'a str,
    pub looped: bool,
    /// The config names an effect instead of a file: there is no default cover at all.
    pub no_file: bool,
    pub speed: f64,
    pub max_fps: u16,
    pub backend: &'a str,
    pub gpu_device: &'a str,
    /// Device number of the compositor's DRM node, 0 if unknown.
    pub render_dev: u64,
    /// Compositor supports direct GLES3 NV12 upload for CPU video frames.
    pub cpu_nv12: bool,
    /// Enable background optimization of heavy video covers.
    pub optimize: bool,
    /// Optional persistent cache directory for optimized videos (`""` = RAM-only `memfd`).
    pub optimize_cache_dir: &'a str,
}

/// Config error: shown to the user, defaults are used instead.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigError {
    UnknownBackend(String),
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownBackend(b) => {
                write!(
                    f,
                    "noshare-cover: unknown backend \"{b}\", expected auto, gpu, cpu, vulkan, vaapi or nvdec"
                )
            }
        }
    }
}

impl std::error::Error for ConfigError {}

impl Settings {
    pub fn from_raw(raw: &RawSettings<'_>) -> (Self, Option<ConfigError>) {
        let mut err = None;
        let backend = Backend::parse(raw.backend).unwrap_or_else(|| {
            err = Some(ConfigError::UnknownBackend(raw.backend.to_owned()));
            Backend::Auto
        });

        let path_cover = if raw.no_file {
            PathBuf::new()
        } else if raw.path_cover.trim().is_empty() {
            default_media_path()
        } else {
            expand_home(raw.path_cover.trim())
        };

        let gpu_device = match raw.gpu_device.trim() {
            "" | "auto" => None,
            dev => Some(expand_home(dev)),
        };

        let optimize_cache_dir = match raw.optimize_cache_dir.trim() {
            "" => None,
            dir => Some(expand_home(dir)),
        };

        let settings = Self {
            path_cover,
            looped: raw.looped,
            speed: sanitize_speed(raw.speed),
            max_fps: sanitize_max_fps(i64::from(raw.max_fps)),
            backend,
            gpu_device,
            compositor: crate::gpu::device_of_dev(raw.render_dev),
            cpu_nv12: raw.cpu_nv12,
            nv12_mods: Vec::new(),
            gl_uuids: None,
            optimize: raw.optimize,
            optimize_cache_dir,
        };
        (settings, err)
    }

    /// Default playback parameters (no window rules applied).
    pub fn default_play(&self) -> PlayParams {
        PlayParams {
            path: self.path_cover.clone(),
            speed: self.speed,
            looped: self.looped,
            max_fps: self.max_fps,
        }
    }
}

/// What to play in a given window and how. Identical parameters share one
/// decoder and one texture, no matter how many windows show them.
#[derive(Debug, Clone)]
pub struct PlayParams {
    pub path: PathBuf,
    pub speed: f64,
    pub looped: bool,
    /// Output frame-rate cap (`0` = native/unlimited, clamped `0..=240`).
    pub max_fps: u16,
}

impl PlayParams {
    /// Apply overrides from a window rule. Empty values are left untouched.
    pub fn with_rule(
        mut self,
        path: Option<&str>,
        speed: Option<&str>,
        looped: Option<&str>,
    ) -> Self {
        if let Some(p) = path.map(str::trim).filter(|p| !p.is_empty()) {
            self.path = expand_home(p);
        }
        if let Some(s) = speed.map(str::trim).filter(|s| !s.is_empty()) {
            self.speed = sanitize_speed(s.parse().unwrap_or(1.0));
        }
        if let Some(l) = looped.map(str::trim).filter(|l| !l.is_empty()) {
            self.looped = truthy(l);
        }
        self
    }

    /// Apply all rule overrides including optional `fps`. Returns a warning message if
    /// `fps` was non-empty and invalid (keeping the inherited `max_fps` in that case).
    pub fn with_rule_full(
        mut self,
        path: Option<&str>,
        speed: Option<&str>,
        looped: Option<&str>,
        fps: Option<&str>,
    ) -> (Self, Option<String>) {
        self = self.with_rule(path, speed, looped);
        let mut warn = None;
        if let Some(f) = fps.map(str::trim).filter(|f| !f.is_empty()) {
            if let Some(parsed) = parse_max_fps(f) {
                self.max_fps = parsed;
            } else {
                warn = Some(format!(
                    "noshare-cover: invalid rule fps \"{f}\", expected integer 0..={MAX_FPS_LIMIT}"
                ));
            }
        }
        (self, warn)
    }
}

// speed is compared bitwise: 1.0 and 1.0000001 are different keys, which is fine;
// NaN never gets here (sanitize_speed).
impl PartialEq for PlayParams {
    fn eq(&self, other: &Self) -> bool {
        self.path == other.path
            && self.speed.to_bits() == other.speed.to_bits()
            && self.looped == other.looped
            && self.max_fps == other.max_fps
    }
}
impl Eq for PlayParams {}
impl Hash for PlayParams {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.path.hash(state);
        self.speed.to_bits().hash(state);
        self.looped.hash(state);
        self.max_fps.hash(state);
    }
}

/// Upper bound on `fps` / `no_screen_share_cover_fps` cap (`0` = native/unlimited).
pub const MAX_FPS_LIMIT: u16 = 240;

/// Clamps an FPS cap to `0..=240` (`<= 0` means native/unlimited).
pub fn sanitize_max_fps(fps: i64) -> u16 {
    if fps <= 0 {
        0
    } else {
        fps.min(i64::from(MAX_FPS_LIMIT)) as u16
    }
}

/// Parses a rule `fps` override (`"0"`, `"off"`, `"unlimited"`, `"native"`, or an integer).
pub fn parse_max_fps(raw: &str) -> Option<u16> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("off")
        || trimmed.eq_ignore_ascii_case("unlimited")
        || trimmed.eq_ignore_ascii_case("native")
    {
        return Some(0);
    }
    trimmed.parse::<i64>().ok().map(sanitize_max_fps)
}

/// Speed ≤ 0, NaN and infinity become 1.0; the rest is kept within what the time
/// arithmetic can take (a `Duration` times 1e300 panics).
pub fn sanitize_speed(speed: f64) -> f64 {
    if speed.is_finite() && speed > 0.0 {
        speed.clamp(0.01, 100.0)
    } else {
        1.0
    }
}

/// Same as the original plugin: anything except 0/false/no/off is true.
pub fn truthy(raw: &str) -> bool {
    !matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "0" | "false" | "no" | "off"
    )
}

pub fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(PathBuf::from)
}

/// `~` and `~/…` expand to the home directory; everything else is kept as is.
pub fn expand_home(path: &str) -> PathBuf {
    if path == "~" {
        return home_dir().unwrap_or_else(|| PathBuf::from(path));
    }
    if let Some(rest) = path.strip_prefix("~/")
        && let Some(home) = home_dir()
    {
        return home.join(rest);
    }
    PathBuf::from(path)
}

/// Default file: the first existing one from the list in `~/.config/hypr`, as before.
/// Empty when none of them exists: without `path_cover` the default cover is optional,
/// windows without a cover of their own just get the black box.
pub fn default_media_path() -> PathBuf {
    default_media_path_in(&config_dir())
}

fn config_dir() -> PathBuf {
    home_dir().unwrap_or_default().join(".config").join("hypr")
}

fn default_media_path_in(dir: &Path) -> PathBuf {
    const NAMES: [&str; 5] = [
        "noshare-cover.gif",
        "noshare-cover.jpg",
        "noshare-cover.jpeg",
        "noshare-cover.png",
        "noshare-cover.mp4",
    ];
    NAMES
        .iter()
        .map(|name| dir.join(name))
        .find(|p| p.exists())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speed_stays_within_what_the_clock_can_take() {
        assert_eq!(sanitize_speed(1.5), 1.5);
        assert_eq!(sanitize_speed(1e300), 100.0);
        assert_eq!(sanitize_speed(1e-25), 0.01);
        assert_eq!(sanitize_speed(0.0), 1.0);
        assert_eq!(sanitize_speed(f64::NAN), 1.0);
        // what used to panic: a duration times such a speed
        let mut clock = crate::clock::PlaybackClock::new(sanitize_speed(1e300), true);
        let t = std::time::Instant::now();
        clock.position(t, None);
        clock.position(t + std::time::Duration::from_secs(3600 * 24 * 365), None);
    }

    #[test]
    fn an_effect_for_a_cover_means_no_default_file() {
        let raw = RawSettings {
            no_file: true,
            ..RawSettings::default()
        };
        let (s, err) = Settings::from_raw(&raw);
        assert_eq!(s.path_cover, PathBuf::new());
        assert!(err.is_none());
    }

    #[test]
    fn backend_parse() {
        assert_eq!(Backend::parse(""), Some(Backend::Auto));
        assert_eq!(Backend::parse(" GPU "), Some(Backend::Gpu));
        assert_eq!(Backend::parse("hw"), Some(Backend::Gpu));
        assert_eq!(Backend::parse("cpu"), Some(Backend::Cpu));
        assert_eq!(Backend::parse("vulkan"), Some(Backend::Vulkan));
        assert_eq!(Backend::parse("vk"), Some(Backend::Vulkan));
        assert_eq!(Backend::parse("vaapi"), Some(Backend::Vaapi));
        assert_eq!(Backend::parse("va"), Some(Backend::Vaapi));
        assert_eq!(Backend::parse("nvdec"), Some(Backend::Nvdec));
        assert_eq!(Backend::parse("cuda"), Some(Backend::Nvdec));
        assert_eq!(Backend::parse("dxva"), None);
    }

    #[test]
    fn unknown_backend_falls_back_with_error() {
        let raw = RawSettings {
            path_cover: "/x.gif",
            looped: true,
            no_file: false,
            speed: 1.0,
            max_fps: 300,
            backend: "dxva",
            gpu_device: "",
            render_dev: 0,
            cpu_nv12: true,
            optimize: false,
            optimize_cache_dir: "",
        };
        let (s, err) = Settings::from_raw(&raw);
        assert_eq!(s.backend, Backend::Auto);
        assert!(s.cpu_nv12);
        assert_eq!(s.max_fps, MAX_FPS_LIMIT);
        assert_eq!(err, Some(ConfigError::UnknownBackend("dxva".into())));
    }

    #[test]
    fn speed_is_sanitized() {
        assert_eq!(sanitize_speed(0.0), 1.0);
        assert_eq!(sanitize_speed(-2.0), 1.0);
        assert_eq!(sanitize_speed(f64::NAN), 1.0);
        assert_eq!(sanitize_speed(2.5), 2.5);
    }

    #[test]
    fn truthy_matches_original_plugin() {
        for f in ["0", "false", "No", " off "] {
            assert!(!truthy(f), "{f}");
        }
        for t in ["1", "true", "yes", "on", "whatever"] {
            assert!(truthy(t), "{t}");
        }
    }

    #[test]
    fn rule_overrides_only_non_empty() {
        let base = PlayParams {
            path: "/a.gif".into(),
            speed: 1.0,
            looped: true,
            max_fps: 30,
        };
        let p = base.clone().with_rule(Some(""), Some("2"), Some("off"));
        assert_eq!(p.path, PathBuf::from("/a.gif"));
        assert_eq!(p.speed, 2.0);
        assert!(!p.looped);
        assert_eq!(p.max_fps, 30);
        let bad = base.clone().with_rule(None, Some("-1"), None);
        assert_eq!(bad.speed, 1.0);

        // Rule fps override: 0 = unlimited, >240 clamps, invalid warns and keeps inherited
        let (p_unlim, w0) = base.clone().with_rule_full(None, None, None, Some("0"));
        assert_eq!(p_unlim.max_fps, 0);
        assert!(w0.is_none());
        let (p_clamp, w1) = base.clone().with_rule_full(None, None, None, Some("500"));
        assert_eq!(p_clamp.max_fps, MAX_FPS_LIMIT);
        assert!(w1.is_none());
        let (p_bad, w2) = base.with_rule_full(None, None, None, Some("fast"));
        assert_eq!(p_bad.max_fps, 30);
        assert!(w2.is_some());
    }

    #[test]
    fn default_media_prefers_first_existing() {
        let dir = std::env::temp_dir().join(format!("nsc-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(default_media_path_in(&dir), PathBuf::new());
        std::fs::write(dir.join("noshare-cover.png"), b"x").unwrap();
        assert_eq!(default_media_path_in(&dir), dir.join("noshare-cover.png"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn optimize_defaults_and_cache_dir_expansion() {
        let def = Settings::default();
        assert!(def.optimize);
        assert!(def.optimize_cache_dir.is_none());

        let (s_empty, err) = Settings::from_raw(&RawSettings {
            optimize: true,
            optimize_cache_dir: "   ",
            ..RawSettings::default()
        });
        assert!(err.is_none());
        assert!(s_empty.optimize);
        assert!(s_empty.optimize_cache_dir.is_none());

        let (s_tilde, err) = Settings::from_raw(&RawSettings {
            optimize: true,
            optimize_cache_dir: " ~/cache/nsc ",
            ..RawSettings::default()
        });
        assert!(err.is_none());
        assert!(s_tilde.optimize);
        assert_eq!(s_tilde.optimize_cache_dir, Some(expand_home("~/cache/nsc")));
    }
}
