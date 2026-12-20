// Copyright 2023 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! VA-API backend, video-frame pool, and VA-API stateless video decoders split out of
//! `cros-codecs` so pure bitstream parsers compile in parallel with `cros-libva`.

pub mod backend;
pub mod codec;
pub mod decoder;
pub(crate) mod error;
pub mod video_frame;

pub use libva;

/// No-op logging shim matching `cros-codecs` (gpu-helper installs no logger).
#[allow(unused_macros)]
pub(crate) mod log {
    macro_rules! noop {
        ($($tt:tt)*) => {{}};
    }
    #[allow(unused_imports)]
    pub(crate) use noop as debug;
    #[allow(unused_imports)]
    pub(crate) use noop as error;
    #[allow(unused_imports)]
    pub(crate) use noop as info;
    #[allow(unused_imports)]
    pub(crate) use noop as trace;
    #[allow(unused_imports)]
    pub(crate) use noop as warn;
}

use std::rc::Rc;

use cros_codecs::decoder::stateless::{
    DynStatelessVideoDecoder, NewStatelessDecoderError, StatelessDecoder, StatelessVideoDecoder,
};
use cros_codecs::BlockingMode;

use crate::backend::vaapi::decoder::VaapiBackend;
use crate::decoder::av1::Av1;
use crate::decoder::vp8::Vp8;
use crate::decoder::vp9::Vp9;
use crate::decoder::VaapiStatelessDecoder;
use crate::video_frame::VideoFrame;

pub fn new_h264_vaapi<V: VideoFrame + 'static>(
    display: Rc<libva::Display>,
    blocking_mode: BlockingMode,
) -> Result<DynStatelessVideoDecoder<V>, NewStatelessDecoderError> {
    let dec = StatelessDecoder::<cros_codecs::decoder::stateless::h264::H264, _>::new(
        VaapiBackend::new(display, true),
        blocking_mode,
    )?;
    Ok(dec.into_trait_object())
}

pub fn new_h265_vaapi<V: VideoFrame + 'static>(
    display: Rc<libva::Display>,
    blocking_mode: BlockingMode,
) -> Result<DynStatelessVideoDecoder<V>, NewStatelessDecoderError> {
    let dec = StatelessDecoder::<cros_codecs::decoder::stateless::h265::H265, _>::new(
        VaapiBackend::new(display, true),
        blocking_mode,
    )?;
    Ok(dec.into_trait_object())
}

pub fn new_vp8_vaapi<V: VideoFrame + 'static>(
    display: Rc<libva::Display>,
    blocking_mode: BlockingMode,
) -> Result<DynStatelessVideoDecoder<V>, NewStatelessDecoderError> {
    let dec = VaapiStatelessDecoder::<Vp8, _>::new(VaapiBackend::new(display, true), blocking_mode)?;
    Ok(dec.into_trait_object())
}

pub fn new_vp9_vaapi<V: VideoFrame + 'static>(
    display: Rc<libva::Display>,
    blocking_mode: BlockingMode,
) -> Result<DynStatelessVideoDecoder<V>, NewStatelessDecoderError> {
    let dec = VaapiStatelessDecoder::<Vp9, _>::new(VaapiBackend::new(display, true), blocking_mode)?;
    Ok(dec.into_trait_object())
}

pub fn new_av1_vaapi<V: VideoFrame + 'static>(
    display: Rc<libva::Display>,
    blocking_mode: BlockingMode,
) -> Result<DynStatelessVideoDecoder<V>, NewStatelessDecoderError> {
    let dec = VaapiStatelessDecoder::<Av1, _>::new(VaapiBackend::new(display, true), blocking_mode)?;
    Ok(dec.into_trait_object())
}
