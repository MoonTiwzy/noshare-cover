// Copyright 2023 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! VA-API stateless video decoders.

pub mod av1;
mod h264_vaapi;
mod h265_vaapi;
pub mod vp8;
pub mod vp9;

use std::collections::VecDeque;

use cros_codecs::decoder::stateless::{
    DecodeError, NewStatelessDecoderError, StatelessCodec, StatelessDecoderBackend,
    StatelessDecoderBackendPicture, StatelessVideoDecoder,
};
use cros_codecs::decoder::DecoderEvent;
use cros_codecs::{BlockingMode, Resolution};

#[derive(Clone, Default)]
pub(crate) enum DecodingState<F> {
    #[default]
    AwaitingStreamInfo,
    AwaitingFormat(F),
    Decoding,
    Reset,
    #[allow(dead_code)]
    FlushingForDRC,
}

pub(crate) struct ReadyFramesQueue<T> {
    pub(crate) queue: VecDeque<T>,
}

impl<T> ReadyFramesQueue<T> {
    pub(crate) fn new() -> Self {
        Self { queue: VecDeque::new() }
    }

    pub(crate) fn push(&mut self, handle: T) {
        self.queue.push_back(handle);
    }
}

impl<T> Iterator for ReadyFramesQueue<T> {
    type Item = T;

    fn next(&mut self) -> Option<T> {
        self.queue.pop_front()
    }
}

/// Local stateless decoder wrapper for VA-API-only codecs (AV1, VP8, VP9).
pub struct VaapiStatelessDecoder<C, B>
where
    C: StatelessCodec,
    B: StatelessDecoderBackend + StatelessDecoderBackendPicture<C>,
{
    pub(crate) coded_resolution: Resolution,
    pub(crate) blocking_mode: BlockingMode,
    pub(crate) ready_queue: ReadyFramesQueue<B::Handle>,
    pub(crate) decoding_state: DecodingState<C::FormatInfo>,
    pub(crate) backend: B,
    pub(crate) codec: C::DecoderState<B::Handle, B::Picture>,
}

impl<C, B> VaapiStatelessDecoder<C, B>
where
    C: StatelessCodec,
    B: StatelessDecoderBackend + StatelessDecoderBackendPicture<C>,
    C::DecoderState<B::Handle, B::Picture>: Default,
{
    pub fn new(backend: B, blocking_mode: BlockingMode) -> Result<Self, NewStatelessDecoderError> {
        Ok(Self {
            backend,
            blocking_mode,
            coded_resolution: Default::default(),
            decoding_state: Default::default(),
            ready_queue: ReadyFramesQueue::new(),
            codec: Default::default(),
        })
    }

    pub(crate) fn await_format_change(&mut self, format_info: C::FormatInfo) {
        self.decoding_state = DecodingState::AwaitingFormat(format_info);
    }

    #[allow(dead_code)]
    pub(crate) fn wait_for_drc_flush(&mut self) -> Result<(), DecodeError> {
        if matches!(self.decoding_state, DecodingState::FlushingForDRC) {
            if self.ready_queue.queue.is_empty() {
                self.backend.reset_backend()?;
                self.decoding_state = DecodingState::Reset;
            } else {
                return Err(DecodeError::CheckEvents);
            }
        }
        Ok(())
    }

    pub(crate) fn query_next_event<F>(&mut self, on_format_changed: F) -> Option<DecoderEvent<B::Handle>>
    where
        Self: StatelessVideoDecoder<Handle = B::Handle>,
        C::FormatInfo: Clone,
        F: Fn(&mut Self, &C::FormatInfo) + 'static,
    {
        self.ready_queue.next().map(DecoderEvent::FrameReady).or_else(|| {
            if let DecodingState::AwaitingFormat(format_info) = self.decoding_state.clone() {
                on_format_changed(self, &format_info);
                self.decoding_state = DecodingState::Reset;
                Some(DecoderEvent::FormatChanged)
            } else {
                None
            }
        })
    }
}
