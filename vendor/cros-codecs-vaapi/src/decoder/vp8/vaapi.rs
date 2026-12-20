// Copyright 2022 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

use std::convert::TryFrom;
use std::rc::Rc;

use crate::error::{err, AnyResult, Context};
use libva::BufferType;
use libva::IQMatrix;
use libva::IQMatrixBufferVP8;
use libva::ProbabilityDataBufferVP8;

use crate::backend::vaapi::decoder::va_surface_id;
use crate::backend::vaapi::decoder::VaStreamInfo;
use crate::backend::vaapi::decoder::VaapiBackend;
use crate::backend::vaapi::decoder::VaapiPicture;
use crate::codec::vp8::parser::Header;
use crate::codec::vp8::parser::MbLfAdjustments;
use crate::codec::vp8::parser::Segmentation;
use crate::decoder::vp8::StatelessVp8DecoderBackend;
use crate::decoder::vp8::Vp8;
use cros_codecs::decoder::stateless::NewPictureError;
use cros_codecs::decoder::stateless::NewPictureResult;
use cros_codecs::decoder::stateless::StatelessBackendResult;
use cros_codecs::decoder::stateless::StatelessDecoderBackend;
use cros_codecs::decoder::stateless::StatelessDecoderBackendPicture;
use cros_codecs::decoder::DecodedHandle;
use crate::video_frame::VideoFrame;
use cros_codecs::Rect;
use cros_codecs::Resolution;

/// The number of surfaces to allocate for this codec. Same as GStreamer's vavp8dec.
const NUM_SURFACES: usize = 7;

impl VaStreamInfo for &Header {
    fn va_profile(&self) -> AnyResult<i32> {
        Ok(libva::VAProfile::VAProfileVP8Version0_3)
    }

    fn rt_format(&self) -> AnyResult<u32> {
        Ok(libva::VA_RT_FORMAT_YUV420)
    }

    fn min_num_surfaces(&self) -> usize {
        NUM_SURFACES
    }

    fn coded_size(&self) -> Resolution {
        Resolution::from((self.width as u32, self.height as u32))
    }

    fn visible_rect(&self) -> Rect {
        Rect { x: 0, y: 0, width: self.coded_size().width, height: self.coded_size().height }
    }
}

/// A clamp such that min <= x <= max
fn clamp<T: PartialOrd>(x: T, low: T, high: T) -> T {
    if x > high {
        high
    } else if x < low {
        low
    } else {
        x
    }
}

fn build_iq_matrix(
    frame_hdr: &Header,
    segmentation: &Segmentation,
) -> AnyResult<libva::BufferType> {
    let mut quantization_index: [[u16; 6]; 4] = Default::default();

    for (i, quantization_index) in quantization_index.iter_mut().enumerate() {
        let mut qi_base: i16;

        if segmentation.segmentation_enabled {
            qi_base = i16::from(segmentation.quantizer_update_value[i]);
            if !segmentation.segment_feature_mode {
                qi_base += i16::from(frame_hdr.quant_indices.y_ac_qi);
            }
        } else {
            qi_base = i16::from(frame_hdr.quant_indices.y_ac_qi);
        }

        let mut qi = qi_base;
        quantization_index[0] = u16::try_from(clamp(qi, 0, 127)).map_err(|e| e.to_string())?;
        qi = qi_base + i16::from(frame_hdr.quant_indices.y_dc_delta);
        quantization_index[1] = u16::try_from(clamp(qi, 0, 127)).map_err(|e| e.to_string())?;
        qi = qi_base + i16::from(frame_hdr.quant_indices.y2_dc_delta);
        quantization_index[2] = u16::try_from(clamp(qi, 0, 127)).map_err(|e| e.to_string())?;
        qi = qi_base + i16::from(frame_hdr.quant_indices.y2_ac_delta);
        quantization_index[3] = u16::try_from(clamp(qi, 0, 127)).map_err(|e| e.to_string())?;
        qi = qi_base + i16::from(frame_hdr.quant_indices.uv_dc_delta);
        quantization_index[4] = u16::try_from(clamp(qi, 0, 127)).map_err(|e| e.to_string())?;
        qi = qi_base + i16::from(frame_hdr.quant_indices.uv_ac_delta);
        quantization_index[5] = u16::try_from(clamp(qi, 0, 127)).map_err(|e| e.to_string())?;
    }

    Ok(BufferType::IQMatrix(IQMatrix::VP8(IQMatrixBufferVP8::new(quantization_index))))
}

fn build_probability_table(frame_hdr: &Header) -> libva::BufferType {
    BufferType::Probability(ProbabilityDataBufferVP8::new(frame_hdr.coeff_prob))
}

fn build_pic_param(
    frame_hdr: &Header,
    resolution: &Resolution,
    seg: &Segmentation,
    adj: &MbLfAdjustments,
    last: u32,
    golden: u32,
    alt: u32,
) -> AnyResult<libva::BufferType> {
    let mut loop_filter_level: [u8; 4] = Default::default();
    let mut loop_filter_deltas_ref_frame: [i8; 4] = Default::default();
    let mut loop_filter_deltas_mode: [i8; 4] = Default::default();

    for i in 0..4 {
        let mut level;
        if seg.segmentation_enabled {
            level = seg.lf_update_value[i];
            if !seg.segment_feature_mode {
                level += i8::try_from(frame_hdr.loop_filter_level).map_err(|e| e.to_string())?;
            }
        } else {
            level = i8::try_from(frame_hdr.loop_filter_level).map_err(|e| e.to_string())?;
        }

        loop_filter_level[i] = clamp(u8::try_from(level).map_err(|e| e.to_string())?, 0, 63);
        loop_filter_deltas_ref_frame[i] = adj.ref_frame_delta[i];
        loop_filter_deltas_mode[i] = adj.mb_mode_delta[i];
    }

    let pic_fields = libva::VP8PicFields::new(
        u32::from(!frame_hdr.key_frame),
        u32::from(frame_hdr.version),
        u32::from(seg.segmentation_enabled),
        u32::from(seg.update_mb_segmentation_map),
        u32::from(seg.update_segment_feature_data),
        u32::from(frame_hdr.filter_type),
        u32::from(frame_hdr.sharpness_level),
        u32::from(adj.loop_filter_adj_enable),
        u32::from(adj.mode_ref_lf_delta_update),
        u32::from(frame_hdr.sign_bias_golden),
        u32::from(frame_hdr.sign_bias_alternate),
        u32::from(frame_hdr.mb_no_coeff_skip),
        u32::from(frame_hdr.loop_filter_level == 0),
    );

    let bool_coder_ctx = libva::BoolCoderContextVPX::new(
        u8::try_from(frame_hdr.bd_range).map_err(|e| e.to_string())?,
        u8::try_from(frame_hdr.bd_value).map_err(|e| e.to_string())?,
        u8::try_from(frame_hdr.bd_count).map_err(|e| e.to_string())?,
    );

    let pic_param = libva::PictureParameterBufferVP8::new(
        resolution.width,
        resolution.height,
        last,
        golden,
        alt,
        &pic_fields,
        seg.segment_prob,
        loop_filter_level,
        loop_filter_deltas_ref_frame,
        loop_filter_deltas_mode,
        frame_hdr.prob_skip_false,
        frame_hdr.prob_intra,
        frame_hdr.prob_last,
        frame_hdr.prob_golden,
        frame_hdr.mode_probs.intra_16x16_prob,
        frame_hdr.mode_probs.intra_chroma_prob,
        frame_hdr.mv_prob,
        &bool_coder_ctx,
    );

    Ok(libva::BufferType::PictureParameter(libva::PictureParameter::VP8(pic_param)))
}

fn build_slice_param(frame_hdr: &Header, slice_size: usize) -> AnyResult<libva::BufferType> {
    let mut partition_size: [u32; 9] = Default::default();
    let num_of_partitions = frame_hdr.num_dct_partitions() + 1;

    partition_size[0] = frame_hdr.first_part_size - ((frame_hdr.header_size + 7) >> 3);

    partition_size[1..num_of_partitions]
        .clone_from_slice(&frame_hdr.partition_size[..(num_of_partitions - 1)]);

    Ok(libva::BufferType::SliceParameter(libva::SliceParameter::VP8(
        libva::SliceParameterBufferVP8::new(
            u32::try_from(slice_size).map_err(|e| e.to_string())?,
            u32::from(frame_hdr.data_chunk_size),
            0,
            frame_hdr.header_size,
            u8::try_from(num_of_partitions).map_err(|e| e.to_string())?,
            partition_size,
        ),
    )))
}

impl<V: VideoFrame> StatelessDecoderBackendPicture<Vp8> for VaapiBackend<V> {
    type Picture = VaapiPicture<V>;
}

impl<V: VideoFrame> StatelessVp8DecoderBackend for VaapiBackend<V> {
    fn new_sequence(&mut self, header: &Header) -> StatelessBackendResult<()> {
        self.new_sequence(header)
    }

    fn new_picture(
        &mut self,
        timestamp: u64,
        alloc_cb: &mut dyn FnMut() -> Option<
            <<Self as StatelessDecoderBackend>::Handle as DecodedHandle>::Frame,
        >,
    ) -> NewPictureResult<Self::Picture> {
        let context = Rc::clone(self.context()?);
        let frame = alloc_cb().ok_or(NewPictureError::OutOfOutputBuffers)?;
        Ok(VaapiPicture::new(timestamp, context, frame)?)
    }

    fn submit_picture(
        &mut self,
        mut picture: Self::Picture,
        hdr: &Header,
        last_ref: &Option<Self::Handle>,
        golden_ref: &Option<Self::Handle>,
        alt_ref: &Option<Self::Handle>,
        bitstream: &[u8],
        segmentation: &Segmentation,
        mb_lf_adjust: &MbLfAdjustments,
    ) -> StatelessBackendResult<Self::Handle> {
        let last_ref = va_surface_id(last_ref);
        let golden_ref = va_surface_id(golden_ref);
        let alt_ref = va_surface_id(alt_ref);

        let coded_resolution =
            self.stream_info().ok_or_else(|| err!("No stream info found!"))?.coded_resolution;
        let context = self.context()?;

        let iq_buffer = context
            .create_buffer(build_iq_matrix(hdr, segmentation)?)
            .context("while creating IQ matrix buffer")?;

        let probs = context
            .create_buffer(build_probability_table(hdr))
            .context("while creating probability table buffer")?;

        let pic_param = context
            .create_buffer(build_pic_param(
                hdr,
                &coded_resolution,
                segmentation,
                mb_lf_adjust,
                last_ref,
                golden_ref,
                alt_ref,
            )?)
            .context("while creating pic params buffer")?;

        let slice_param = context
            .create_buffer(build_slice_param(hdr, bitstream.len())?)
            .context("while creating slice params buffer")?;

        let slice_data = context
            .create_buffer(libva::BufferType::SliceData(Vec::from(bitstream)))
            .context("while creating slice data buffer")?;

        // Add buffers with the parsed data.
        picture.add_buffer(iq_buffer);
        picture.add_buffer(probs);
        picture.add_buffer(pic_param);
        picture.add_buffer(slice_param);
        picture.add_buffer(slice_data);

        self.process_picture::<Vp8>(picture)
    }
}

