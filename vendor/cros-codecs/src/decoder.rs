// Copyright 2022 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Encoded stream decoding.

pub mod stateless;

use std::collections::VecDeque;
use std::sync::Arc;

pub use crate::BlockingMode;

use crate::DecodedFormat;
use crate::Rect;
use crate::Resolution;

/// Information about the current stream.
#[derive(Clone, Debug)]
pub struct StreamInfo {
    /// Pixel format for the output frames expected by the decoder.
    pub format: DecodedFormat,
    /// Coded resolution of the stream.
    pub coded_resolution: Resolution,
    /// Display resolution of the stream.
    pub display_resolution: Resolution,
    /// Minimum number of output frames per layer required for decoding to proceed.
    pub min_num_frames: usize,
}

/// Events that can be retrieved using the `next_event` method of a decoder.
pub enum DecoderEvent<H: DecodedHandle> {
    /// The next frame has been decoded.
    FrameReady(H),
    /// The format of the stream has changed and action is required.
    FormatChanged,
}

/// The handle type used by the decoder backend.
pub trait DecodedHandle {
    type Frame;

    fn video_frame(&self) -> Arc<Self::Frame>;

    /// Returns the timestamp of the picture.
    fn timestamp(&self) -> u64;

    /// Returns the coded resolution at the time this handle was decoded.
    fn coded_resolution(&self) -> Resolution;

    /// Returns the display resolution at the time this handle was decoded.
    fn display_resolution(&self) -> Resolution;

    /// Returns the visible crop rectangle `(x, y, width, height)` at the time this handle was decoded.
    fn visible_rect(&self) -> Rect {
        Rect::from(self.display_resolution())
    }

    /// Returns `true` if this handle has been completely decoded.
    fn is_ready(&self) -> bool;

    /// Wait until this handle has been completely rendered.
    fn sync(&self) -> Result<(), String>;
}

/// Implementation for any boxed [`DecodedHandle`], including trait objects.
impl<H> DecodedHandle for Box<H>
where
    H: DecodedHandle + ?Sized,
{
    type Frame = H::Frame;

    fn video_frame(&self) -> Arc<Self::Frame> {
        self.as_ref().video_frame()
    }

    fn timestamp(&self) -> u64 {
        self.as_ref().timestamp()
    }

    fn coded_resolution(&self) -> Resolution {
        self.as_ref().coded_resolution()
    }

    fn display_resolution(&self) -> Resolution {
        self.as_ref().display_resolution()
    }

    fn visible_rect(&self) -> Rect {
        self.as_ref().visible_rect()
    }

    fn is_ready(&self) -> bool {
        self.as_ref().is_ready()
    }

    fn sync(&self) -> Result<(), String> {
        self.as_ref().sync()
    }
}

/// Trait object for [`DecodedHandle`]s using a specific frame carrier.
pub type DynDecodedHandle<F> = Box<dyn DecodedHandle<Frame = F>>;

/// Queue of decoded frames waiting to be consumed by the client.
struct ReadyFramesQueue<T> {
    queue: VecDeque<T>,
}

impl<T> ReadyFramesQueue<T> {
    fn new() -> Self {
        Self { queue: VecDeque::new() }
    }

    fn push(&mut self, handle: T) {
        self.queue.push_back(handle);
    }
}

impl<T> Extend<T> for ReadyFramesQueue<T> {
    fn extend<I: IntoIterator<Item = T>>(&mut self, iter: I) {
        self.queue.extend(iter);
    }
}

impl<T> Iterator for ReadyFramesQueue<T> {
    type Item = T;

    fn next(&mut self) -> Option<T> {
        self.queue.pop_front()
    }
}
