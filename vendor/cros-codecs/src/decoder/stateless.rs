// Copyright 2023 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Stateless decoders.

pub mod h264;
pub mod h265;

use std::fmt;

use crate::decoder::BlockingMode;
use crate::decoder::DecodedHandle;
use crate::decoder::DecoderEvent;
use crate::decoder::DynDecodedHandle;
use crate::decoder::ReadyFramesQueue;
use crate::decoder::StreamInfo;
use crate::error::AnyError;
use crate::Resolution;

/// Error returned by `new_picture` methods of the backend.
#[derive(Debug)]
pub enum NewPictureError {
    /// Indicates that the backend needs one output buffer to be returned before proceeding.
    OutOfOutputBuffers,
    /// An unrecoverable backend error has occurred.
    BackendError(String),
}

impl fmt::Display for NewPictureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfOutputBuffers => {
                f.write_str("need one output buffer to be returned before operation can proceed")
            }
            Self::BackendError(e) => f.write_str(e),
        }
    }
}

impl std::error::Error for NewPictureError {}

impl From<String> for NewPictureError {
    fn from(e: String) -> Self {
        Self::BackendError(e)
    }
}

impl From<AnyError> for NewPictureError {
    fn from(e: AnyError) -> Self {
        Self::BackendError(e.0)
    }
}

pub type NewPictureResult<T> = Result<T, NewPictureError>;

/// Error returned by stateless backend methods.
#[derive(Debug)]
pub enum StatelessBackendError {
    Other(String),
}

impl fmt::Display for StatelessBackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Other(e) => f.write_str(e),
        }
    }
}

impl std::error::Error for StatelessBackendError {}

impl From<String> for StatelessBackendError {
    fn from(e: String) -> Self {
        Self::Other(e)
    }
}

impl From<AnyError> for StatelessBackendError {
    fn from(e: AnyError) -> Self {
        Self::Other(e.0)
    }
}

/// Result type returned by stateless backend methods.
pub type StatelessBackendResult<T> = Result<T, StatelessBackendError>;

#[derive(Clone, Default)]
enum DecodingState<F> {
    #[default]
    AwaitingStreamInfo,
    AwaitingFormat(F),
    Decoding,
    Reset,
    FlushingForDRC,
}

/// Error returned by the [`StatelessVideoDecoder::decode`] method.
#[derive(Debug)]
pub enum DecodeError {
    NotEnoughOutputBuffers(usize),
    CheckEvents,
    ParseFrameError(String),
    DecoderError(String),
    BackendError(StatelessBackendError),
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotEnoughOutputBuffers(n) => {
                write!(f, "not enough output buffers available to continue, need {n} more")
            }
            Self::CheckEvents => {
                f.write_str("cannot accept more input until pending events are processed")
            }
            Self::ParseFrameError(e) => write!(f, "error while parsing frame: {e}"),
            Self::DecoderError(e) => f.write_str(e),
            Self::BackendError(e) => fmt::Display::fmt(e, f),
        }
    }
}

impl std::error::Error for DecodeError {}

impl From<String> for DecodeError {
    fn from(e: String) -> Self {
        Self::DecoderError(e)
    }
}

impl From<AnyError> for DecodeError {
    fn from(e: AnyError) -> Self {
        Self::DecoderError(e.0)
    }
}

impl From<StatelessBackendError> for DecodeError {
    fn from(e: StatelessBackendError) -> Self {
        Self::BackendError(e)
    }
}

impl From<NewPictureError> for DecodeError {
    fn from(err: NewPictureError) -> Self {
        match err {
            NewPictureError::OutOfOutputBuffers => DecodeError::NotEnoughOutputBuffers(1),
            NewPictureError::BackendError(e) => {
                DecodeError::BackendError(StatelessBackendError::Other(e))
            }
        }
    }
}

pub trait StatelessDecoderBackendPicture<Codec: StatelessCodec> {
    type Picture;
}

pub trait StatelessDecoderBackend {
    type Handle: DecodedHandle;

    fn stream_info(&self) -> Option<&StreamInfo>;

    fn reset_backend(&mut self) -> Result<(), String>;
}

pub trait StatelessVideoDecoder {
    type Handle: DecodedHandle;

    fn decode(
        &mut self,
        timestamp: u64,
        bitstream: &[u8],
        alloc_cb: &mut dyn FnMut() -> Option<<Self::Handle as DecodedHandle>::Frame>,
    ) -> Result<usize, DecodeError>;

    fn flush(&mut self) -> Result<(), DecodeError>;

    fn stream_info(&self) -> Option<&StreamInfo>;

    fn next_event(&mut self) -> Option<DecoderEvent<Self::Handle>>;

    fn into_trait_object(self) -> DynStatelessVideoDecoder<<Self::Handle as DecodedHandle>::Frame>
    where
        Self: Sized + 'static,
        Self::Handle: 'static,
    {
        Box::new(DynStatelessVideoDecoderWrapper(self))
    }
}

struct DynStatelessVideoDecoderWrapper<D: StatelessVideoDecoder>(D);

impl<D> StatelessVideoDecoder for DynStatelessVideoDecoderWrapper<D>
where
    D: StatelessVideoDecoder,
    <D as StatelessVideoDecoder>::Handle: 'static,
{
    type Handle = DynDecodedHandle<<D::Handle as DecodedHandle>::Frame>;

    fn decode(
        &mut self,
        timestamp: u64,
        bitstream: &[u8],
        alloc_cb: &mut dyn FnMut() -> Option<<Self::Handle as DecodedHandle>::Frame>,
    ) -> Result<usize, DecodeError> {
        self.0.decode(timestamp, bitstream, alloc_cb)
    }

    fn flush(&mut self) -> Result<(), DecodeError> {
        self.0.flush()
    }

    fn stream_info(&self) -> Option<&StreamInfo> {
        self.0.stream_info()
    }

    fn next_event(&mut self) -> Option<DecoderEvent<Self::Handle>> {
        self.0.next_event().map(|e| match e {
            DecoderEvent::FrameReady(h) => {
                DecoderEvent::FrameReady(Box::new(h) as DynDecodedHandle<_>)
            }
            DecoderEvent::FormatChanged => DecoderEvent::FormatChanged,
        })
    }
}

pub type DynStatelessVideoDecoder<D> = Box<dyn StatelessVideoDecoder<Handle = DynDecodedHandle<D>>>;

pub trait StatelessCodec {
    type FormatInfo;
    type DecoderState<H: DecodedHandle, P>;
}

pub struct StatelessDecoder<C, B>
where
    C: StatelessCodec,
    B: StatelessDecoderBackend + StatelessDecoderBackendPicture<C>,
{
    coded_resolution: Resolution,
    blocking_mode: BlockingMode,
    ready_queue: ReadyFramesQueue<B::Handle>,
    decoding_state: DecodingState<C::FormatInfo>,
    backend: B,
    codec: C::DecoderState<B::Handle, B::Picture>,
}

#[derive(Debug)]
pub enum NewStatelessDecoderError {
    DriverInitialization,
}

impl fmt::Display for NewStatelessDecoderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DriverInitialization => f.write_str("failed to initialize the driver"),
        }
    }
}

impl std::error::Error for NewStatelessDecoderError {}

impl<C, B> StatelessDecoder<C, B>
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

    fn await_format_change(&mut self, format_info: C::FormatInfo) {
        self.decoding_state = DecodingState::AwaitingFormat(format_info);
    }

    fn wait_for_drc_flush(&mut self) -> Result<(), DecodeError> {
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

    fn query_next_event<F>(&mut self, on_format_changed: F) -> Option<DecoderEvent<B::Handle>>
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
