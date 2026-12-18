//! Media sources: image, GIF, video. The registry sees them all the same way:
//! "give me the frame for this position if it changed".

pub mod gif;
pub mod still;
pub mod video;

use std::path::Path;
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
    if !path.exists() {
        return Err(MediaError::Missing(shown));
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
        Kind::Gif => Box::new(gif::GifSource::open(path, play.speed, play.looped)?),
        Kind::Video => Box::new(video::VideoSource::open(
            path,
            play.speed,
            play.looped,
            settings,
        )?),
    })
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
