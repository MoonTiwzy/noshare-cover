// Copyright 2025 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::{Arc, Mutex, Weak};

use cros_codecs::decoder::StreamInfo;
use crate::video_frame::{ReadMapping, VideoFrame};
use cros_codecs::{Fourcc, Resolution};

use libva::Display;

#[derive(Debug)]
pub struct PooledVideoFrame<V: VideoFrame> {
    inner: Option<V>,
    pool: Weak<Mutex<VecDeque<V>>>,
}

impl<V: VideoFrame> PooledVideoFrame<V> {
    #[inline]
    fn frame(&self) -> Result<&V, String> {
        self.inner
            .as_ref()
            .ok_or_else(|| "PooledVideoFrame already released".to_owned())
    }
}

impl<V: VideoFrame> VideoFrame for PooledVideoFrame<V> {
        type MemDescriptor = V::MemDescriptor;

        type NativeHandle = V::NativeHandle;

    fn fourcc(&self) -> Fourcc {
        self.inner.as_ref().map_or(Fourcc::default(), VideoFrame::fourcc)
    }

    fn resolution(&self) -> Resolution {
        self.inner.as_ref().map_or(Resolution::default(), VideoFrame::resolution)
    }

    fn get_plane_size(&self) -> Vec<usize> {
        self.inner.as_ref().map_or_else(Vec::new, VideoFrame::get_plane_size)
    }

    fn get_plane_pitch(&self) -> Vec<usize> {
        self.inner.as_ref().map_or_else(Vec::new, VideoFrame::get_plane_pitch)
    }

    fn map<'a>(&'a self) -> Result<Box<dyn ReadMapping<'a> + 'a>, String> {
        self.frame()?.map()
    }

    fn to_native_handle(&self, display: &Rc<Display>) -> Result<Self::NativeHandle, String> {
        self.frame()?.to_native_handle(display)
    }
}

impl<V: VideoFrame> Drop for PooledVideoFrame<V> {
    fn drop(&mut self) {
        if let Some(frame) = self.inner.take() {
            if let Some(pool) = self.pool.upgrade() {
                if let Ok(mut guard) = pool.lock() {
                    guard.push_back(frame);
                }
            }
        }
    }
}

pub struct FramePool<V: VideoFrame> {
    alloc_cb: Box<dyn FnMut(&StreamInfo) -> Result<V, String> + Send + 'static>,
    pool: Option<Arc<Mutex<VecDeque<V>>>>,
}

impl<V: VideoFrame> FramePool<V> {
    pub fn new(
        alloc_cb: impl FnMut(&StreamInfo) -> Result<V, String> + Send + 'static,
    ) -> FramePool<V> {
        Self { alloc_cb: Box::new(alloc_cb), pool: None }
    }

    pub fn resize(&mut self, stream_info: &StreamInfo) -> Result<(), String> {
        let mut pool: VecDeque<V> = VecDeque::with_capacity(stream_info.min_num_frames);
        for _ in 0..stream_info.min_num_frames {
            pool.push_back((self.alloc_cb)(stream_info)?);
        }
        self.pool = Some(Arc::new(Mutex::new(pool)));
        Ok(())
    }

    pub fn alloc(&mut self) -> Option<PooledVideoFrame<V>> {
        let pool_arc = self.pool.as_ref()?;
        let frame = pool_arc.lock().ok()?.pop_front()?;
        Some(PooledVideoFrame {
            inner: Some(frame),
            pool: Arc::downgrade(pool_arc),
        })
    }
}
