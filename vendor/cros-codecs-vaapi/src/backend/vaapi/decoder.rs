// Copyright 2023 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

use std::cell::RefCell;
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::Arc;

use libva::{
    Buffer, Context, Display, Picture, PictureEnd, PictureNew, PictureSync, Surface,
    SurfaceMemoryDescriptor, VaError,
};

use cros_codecs::decoder::stateless::StatelessBackendResult;
use cros_codecs::decoder::stateless::StatelessCodec;
use cros_codecs::decoder::stateless::StatelessDecoderBackend;
use cros_codecs::decoder::stateless::StatelessDecoderBackendPicture;
use cros_codecs::decoder::DecodedHandle as DecodedHandleTrait;
use cros_codecs::decoder::StreamInfo;
use crate::error::{err, AnyResult, Context as ErrContext};
use crate::video_frame::VideoFrame;
use cros_codecs::DecodedFormat;
use cros_codecs::Rect;
use cros_codecs::Resolution;

/// A decoded frame handle.
pub struct DecodedHandle<V: VideoFrame>(Rc<RefCell<VaapiDecodedHandle<V>>>);

impl<V: VideoFrame> Clone for DecodedHandle<V> {
    fn clone(&self) -> Self {
        Self(Rc::clone(&self.0))
    }
}

impl<V: VideoFrame> std::ops::Deref for DecodedHandle<V> {
    type Target = RefCell<VaapiDecodedHandle<V>>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// Gets the VASurfaceID for the given `picture`.
pub(crate) fn va_surface_id<V: VideoFrame>(
    handle: &Option<DecodedHandle<V>>,
) -> libva::VASurfaceID {
    match handle {
        None => libva::VA_INVALID_SURFACE,
        Some(handle) => handle.borrow().surface().id(),
    }
}

impl<V: VideoFrame> DecodedHandleTrait for DecodedHandle<V> {
    type Frame = V;

    fn video_frame(&self) -> Arc<Self::Frame> {
        self.borrow().backing_frame.clone()
    }

    fn coded_resolution(&self) -> Resolution {
        self.borrow().surface().size().into()
    }

    fn display_resolution(&self) -> Resolution {
        Resolution::from(self.borrow().visible_rect)
    }

    fn visible_rect(&self) -> Rect {
        self.borrow().visible_rect
    }

    fn timestamp(&self) -> u64 {
        self.borrow().timestamp()
    }

    fn is_ready(&self) -> bool {
        self.borrow().state.is_ready().unwrap_or(true)
    }

    fn sync(&self) -> Result<(), String> {
        self.borrow_mut()
            .sync()
            .map_err(|e| format!("while syncing picture: {e}"))
    }
}

/// A trait for providing the basic information needed to setup libva for decoding.
pub(crate) trait VaStreamInfo {
    /// Returns the VA profile of the stream.
    fn va_profile(&self) -> AnyResult<i32>;
    /// Returns the RT format of the stream.
    fn rt_format(&self) -> AnyResult<u32>;
    /// Returns the minimum number of surfaces required to decode the stream.
    fn min_num_surfaces(&self) -> usize;
    /// Returns the coded size of the surfaces required to decode the stream.
    fn coded_size(&self) -> Resolution;
    /// Returns the visible rectangle within the coded size for the stream.
    fn visible_rect(&self) -> Rect;
}

/// Rendering state of a VA picture.
enum PictureState<M: SurfaceMemoryDescriptor> {
    Ready(Picture<PictureSync, Surface<M>>),
    Pending(Picture<PictureEnd, Surface<M>>),
    Invalid,
}

impl<M: SurfaceMemoryDescriptor> PictureState<M> {
    fn sync(&mut self) -> Result<(), VaError> {
        let res;

        (*self, res) = match std::mem::replace(self, PictureState::Invalid) {
            state @ PictureState::Ready(_) => (state, Ok(())),
            PictureState::Pending(picture) => match picture.sync() {
                Ok(picture) => (PictureState::Ready(picture), Ok(())),
                Err((e, picture)) => (PictureState::Pending(picture), Err(e)),
            },
            PictureState::Invalid => unreachable!(),
        };

        res
    }

    fn surface(&self) -> &Surface<M> {
        match self {
            PictureState::Ready(picture) => picture.surface(),
            PictureState::Pending(picture) => picture.surface(),
            PictureState::Invalid => unreachable!(),
        }
    }

    fn timestamp(&self) -> u64 {
        match self {
            PictureState::Ready(picture) => picture.timestamp(),
            PictureState::Pending(picture) => picture.timestamp(),
            PictureState::Invalid => unreachable!(),
        }
    }

    fn is_ready(&self) -> Result<bool, VaError> {
        match self {
            PictureState::Ready(_) => Ok(true),
            PictureState::Pending(picture) => picture
                .surface()
                .query_status()
                .map(|s| s == libva::VASurfaceStatus::VASurfaceReady),
            PictureState::Invalid => unreachable!(),
        }
    }

    fn new_from_same_surface(&self, timestamp: u64) -> Picture<PictureNew, Surface<M>> {
        match &self {
            PictureState::Ready(picture) => Picture::new_from_same_surface(timestamp, picture),
            PictureState::Pending(picture) => Picture::new_from_same_surface(timestamp, picture),
            PictureState::Invalid => unreachable!(),
        }
    }
}

/// VA-API backend handle.
pub struct VaapiDecodedHandle<V: VideoFrame> {
    backing_frame: Arc<V>,
    state: PictureState<<V as VideoFrame>::MemDescriptor>,
    /// Actual visible rectangle `(x, y, width, height)` in the decoded buffer.
    visible_rect: Rect,
}

impl<V: VideoFrame> VaapiDecodedHandle<V> {
    fn new(picture: VaapiPicture<V>, visible_rect: Rect) -> AnyResult<Self> {
        let backing_frame = picture.backing_frame;
        let picture = picture
            .picture
            .begin()
            .map_err(|e| e.to_string())?
            .render()
            .map_err(|e| e.to_string())?
            .end()
            .map_err(|e| e.to_string())?;
        Ok(Self {
            backing_frame,
            state: PictureState::Pending(picture),
            visible_rect,
        })
    }

    fn sync(&mut self) -> Result<(), VaError> {
        self.state.sync()
    }

    pub(crate) fn new_picture_from_same_surface(&self, timestamp: u64) -> VaapiPicture<V> {
        VaapiPicture {
            picture: self.state.new_from_same_surface(timestamp),
            backing_frame: self.backing_frame.clone(),
        }
    }

    pub(crate) fn surface(&self) -> &Surface<<V as VideoFrame>::MemDescriptor> {
        self.state.surface()
    }

    fn timestamp(&self) -> u64 {
        self.state.timestamp()
    }
}

pub struct VaapiBackend<V: VideoFrame> {
    pub display: Rc<Display>,
    context: Option<Rc<Context>>,
    stream_info: StreamInfo,
    visible_rect: Rect,
    _supports_context_reuse: bool,
    _phantom_data: PhantomData<V>,
}

impl<V: VideoFrame> VaapiBackend<V> {
    pub(crate) fn new(display: Rc<libva::Display>, supports_context_reuse: bool) -> Self {
        let init_stream_info = StreamInfo {
            format: DecodedFormat::NV12,
            coded_resolution: Resolution::from((16, 16)),
            display_resolution: Resolution::from((16, 16)),
            min_num_frames: 1,
        };
        let init_visible_rect = Rect::from(init_stream_info.display_resolution);
        // Context is created lazily in `new_sequence` using the stream's actual VAProfile
        // so codecs like AV1/VP9 work even on Mesa builds without H.264 VA-API.
        Self {
            display,
            context: None,
            _supports_context_reuse: supports_context_reuse,
            stream_info: init_stream_info,
            visible_rect: init_visible_rect,
            _phantom_data: Default::default(),
        }
    }

    pub(crate) fn context(&self) -> AnyResult<&Rc<Context>> {
        self.context
            .as_ref()
            .ok_or_else(|| err!("VA-API context not initialized (missing sequence header)"))
    }

    pub(crate) fn new_sequence<StreamData>(
        &mut self,
        stream_params: &StreamData,
    ) -> StatelessBackendResult<()>
    where
        for<'a> &'a StreamData: VaStreamInfo,
    {
        let rt_format = stream_params.rt_format()?;
        // The VA-API backend allocates 8-bit 4:2:0 NV12 decode targets; reject higher bit
        // depths or non-4:2:0 chroma formats so the caller falls back cleanly instead of
        // producing corrupted output.
        if rt_format != libva::VA_RT_FORMAT_YUV420 {
            return Err(err!(
                "VA-API backend supports 8-bit 4:2:0 (NV12) only, stream requires rt_format 0x{rt_format:x}"
            )
            .into());
        }

        let va_profile = stream_params
            .va_profile()
            .context("Could not get VAProfile")?;

        let visible_rect = stream_params.visible_rect();
        let coded_resolution = stream_params.coded_size();
        let min_num_frames = stream_params.min_num_surfaces();

        let config = self
            .display
            .create_config(
                vec![libva::VAConfigAttrib {
                    type_: libva::VAConfigAttribType::VAConfigAttribRTFormat,
                    value: rt_format,
                }],
                va_profile,
                libva::VAEntrypoint::VAEntrypointVLD,
            )
            .context("Could not create VAConfig")?;
        let context = self
            .display
            .create_context::<<V as VideoFrame>::MemDescriptor>(
                &config,
                coded_resolution.width,
                coded_resolution.height,
                None,
                true,
            )
            .context("Could not create VAContext")?;

        self.visible_rect = visible_rect;
        self.stream_info.display_resolution = Resolution::from(visible_rect);
        self.stream_info.coded_resolution = coded_resolution;
        self.stream_info.min_num_frames = min_num_frames;
        self.context = Some(context);

        Ok(())
    }

    pub(crate) fn process_picture<Codec: StatelessCodec>(
        &mut self,
        picture: VaapiPicture<V>,
    ) -> StatelessBackendResult<<Self as StatelessDecoderBackend>::Handle>
    where
        Self: StatelessDecoderBackendPicture<Codec>,
        for<'a> &'a Codec::FormatInfo: VaStreamInfo,
    {
        Ok(DecodedHandle(Rc::new(RefCell::new(VaapiDecodedHandle::new(
            picture,
            self.visible_rect,
        )?))))
    }
}

/// Shortcut for pictures used for the VAAPI backend.
pub struct VaapiPicture<V: VideoFrame> {
    picture: Picture<PictureNew, Surface<V::MemDescriptor>>,
    backing_frame: Arc<V>,
}

impl<V: VideoFrame> VaapiPicture<V> {
    pub(crate) fn new(timestamp: u64, context: Rc<Context>, backing_frame: V) -> AnyResult<Self> {
        let display = context.display();
        let surface = backing_frame
            .to_native_handle(display)
            .context("Failed to export video frame to VA-API picture")?
            .into();
        Ok(Self {
            backing_frame: Arc::new(backing_frame),
            picture: Picture::new(timestamp, context, surface),
        })
    }

    pub fn surface(&self) -> &Surface<V::MemDescriptor> {
        self.picture.surface()
    }

    pub fn add_buffer(&mut self, buffer: Buffer) {
        self.picture.add_buffer(buffer)
    }
}

impl<V: VideoFrame> StatelessDecoderBackend for VaapiBackend<V> {
    type Handle = DecodedHandle<V>;

    fn stream_info(&self) -> Option<&StreamInfo> {
        Some(&self.stream_info)
    }

    fn reset_backend(&mut self) -> Result<(), String> {
        Ok(())
    }
}
