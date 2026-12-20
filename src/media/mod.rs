//! Media sources: image, GIF, video. The registry sees them all the same way:
//! "give me the frame for this position if it changed".

pub mod gif;
pub mod png_dec;
pub mod still;
pub mod video;

use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use crate::config::{PlayParams, Settings};
use crate::frame::Frame;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Still,
    Gif,
    Video,
}

#[derive(Debug)]
pub enum MediaError {
    Missing(String),
    UnknownFormat(String),
    Open { path: String, reason: String },
    Video { path: String, reason: String },
}

impl std::fmt::Display for MediaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Missing(path) => write!(f, "file not found: {path}"),
            Self::UnknownFormat(ext) => write!(f, "unsupported format {ext}"),
            Self::Open { path, reason } => write!(f, "failed to open {path}: {reason}"),
            Self::Video { path, reason } => write!(f, "video {path}: {reason}"),
        }
    }
}

impl std::error::Error for MediaError {}

/// Common source interface.
pub trait Source: Send {
    fn kind(&self) -> Kind;

    /// The frame current at `now`. `None` means the image hasn't changed since
    /// the last call (the shim keeps drawing the old texture). For video, `now`
    /// also signals "someone is watching": without calls the decoder goes to sleep.
    fn poll(&mut self, now: Instant) -> Result<Option<Frame>, MediaError>;

    /// Wait up to `deadline` (or until `cancel` is set) for the first frame during off-thread
    /// cold open (`Loader::load`). Default just calls `poll` once; `VideoSource` overrides
    /// this to wait on its decode thread's condition variable without sleep polling.
    fn wait_first_frame(
        &mut self,
        _deadline: Instant,
        _cancel: &AtomicBool,
    ) -> Result<Option<Frame>, MediaError> {
        self.poll(Instant::now())
    }

    /// The cover reaches the screen for the first time. The loader thread has
    /// already pulled the first frame, possibly long before (covers are opened
    /// ahead of the first capture), so a timeline that started there restarts
    /// here: a GIF that doesn't loop must not have played out unseen.
    fn shown(&mut self) {}

    /// The size the cover is drawn at, in pixels (0 = unknown). A source may hand out
    /// smaller frames then: nobody would see the pixels it leaves out.
    fn set_target(&mut self, _width: u32, _height: u32) {}

    /// Whether a larger target size now requires reopening the file from disk (e.g. a
    /// downscaled still cover whose full-resolution pixels were dropped).
    fn needs_reopen(&self) -> bool {
        false
    }

    /// The compositor couldn't show a frame that came in video memory (its GPU driver
    /// didn't take the dma-buf): from now on frames have to come as pixels.
    fn refuse_video_memory(&mut self) {}

    /// The compositor couldn't show a CPU NV12 frame (e.g. HDR target or unsupported GL
    /// shader path): from now on CPU frames have to come as packed BGRA/XRGB.
    fn refuse_cpu_nv12(&mut self) {}

    /// Drain DMA-BUF `buffer_id`s whose backing memory has been destroyed or trimmed since
    /// the last call so the shim can release its cached EGLImage/GL textures immediately.
    fn take_evicted_buffers(&mut self) -> Vec<u64> {
        Vec::new()
    }

    /// Notify the source that it is currently unrendered (`soft = true` when off-workspace
    /// or occluded during active capture, `soft = false` when capture stops) so it can
    /// release transient GPU buffers.
    fn idle(&mut self, _soft: bool) {}

    /// When the next `poll` will have a new frame: zero if it has one now, `None` if the
    /// picture won't change any more. Asking counts as watching, like `poll`: it is what
    /// keeps a video decoding between two frames.
    fn next_frame_in(&mut self, _now: Instant) -> Option<Duration> {
        None
    }
}

/// Supported extensions, case-insensitive.
pub fn kind_for(path: &Path) -> Option<Kind> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "png" | "jpg" | "jpeg" => Some(Kind::Still),
        "gif" => Some(Kind::Gif),
        "mp4" | "m4v" | "mov" | "webm" | "mkv" => Some(Kind::Video),
        _ => None,
    }
}

/// Open a source by path. The error is ready to show to the user as is.
pub fn open(play: &PlayParams, settings: &Settings) -> Result<Box<dyn Source>, MediaError> {
    let path = &play.path;
    let shown = path.display().to_string();
    let meta = match std::fs::metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(MediaError::Missing(shown));
        }
        Err(e) => {
            return Err(MediaError::Open {
                path: shown,
                reason: e.to_string(),
            });
        }
    };
    if meta.is_dir() {
        return Err(MediaError::Open {
            path: shown,
            reason: "path is a directory".into(),
        });
    }
    if !meta.is_file() {
        return Err(MediaError::Open {
            path: shown,
            reason: "not a regular file".into(),
        });
    }
    let kind = kind_for(path).ok_or_else(|| {
        MediaError::UnknownFormat(
            path.extension()
                .map(|e| format!(".{}", e.to_string_lossy()))
                .unwrap_or_else(|| shown.clone()),
        )
    })?;
    Ok(match kind {
        Kind::Still => Box::new(still::StillSource::open(path)?),
        Kind::Gif => Box::new(gif::GifSource::open(
            path,
            play.speed,
            play.looped,
            play.max_fps,
        )?),
        Kind::Video => Box::new(video::VideoSource::open(
            path,
            play.speed,
            play.looped,
            settings,
            play.max_fps,
        )?),
    })
}

/// Open an already-opened video file (e.g. a sealed `memfd` or cached optimized MP4),
/// preserving `play.path` for diagnostics without checking its path extension.
pub fn open_video_file(
    file: std::fs::File,
    play: &PlayParams,
    settings: &Settings,
) -> Result<Box<dyn Source>, MediaError> {
    Ok(Box::new(video::VideoSource::open_file(
        file,
        &play.path,
        play.speed,
        play.looped,
        settings,
        play.max_fps,
    )?))
}

/// Small helper for sources: milliseconds to Duration without overflow.
pub(crate) fn ms(v: u64) -> Duration {
    Duration::from_millis(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_by_extension() {
        assert_eq!(kind_for(Path::new("a.GIF")), Some(Kind::Gif));
        assert_eq!(kind_for(Path::new("/x/y.jpeg")), Some(Kind::Still));
        assert_eq!(kind_for(Path::new("clip.MKV")), Some(Kind::Video));
        assert_eq!(kind_for(Path::new("clip.avi")), None);
        assert_eq!(kind_for(Path::new("noext")), None);
    }
}
